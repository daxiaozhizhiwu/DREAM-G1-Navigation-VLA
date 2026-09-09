#!/usr/bin/env python3
import math, heapq
from collections import deque
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.qos import DurabilityPolicy
from rclpy.time import Time
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from geometry_msgs.msg import PointStamped, PoseStamped
from std_msgs.msg import Bool, Header
from tf2_ros import Buffer, TransformException, TransformListener

from .frame_utils import (
    quaternion_orientation_is_set,
    transform_planar_pose,
    yaw_from_quaternion,
)

def _dist(a,b):
    dx=a[0]-b[0]; dy=a[1]-b[1]
    return math.hypot(dx,dy)


def _astar_grid_heuristic(x, y, goal_x, goal_y, allow_diagonal=True):
    """Admissible grid-distance lower bound for 4/8-connected motion.

    Every real edge has a turn multiplier >= 1 and a clearance multiplier
    >= 1, so Manhattan / octile distance never overestimates the remaining
    cost even when those penalties are enabled.
    """
    dx = abs(int(goal_x) - int(x))
    dy = abs(int(goal_y) - int(y))
    if not allow_diagonal:
        return float(dx + dy)
    diagonal = min(dx, dy)
    straight = max(dx, dy) - diagonal
    return float(straight + math.sqrt(2.0) * diagonal)


def _world_to_oriented_grid(x, y, origin_x, origin_y, origin_yaw, resolution):
    delta_x = x - origin_x
    delta_y = y - origin_y
    cosine = math.cos(origin_yaw)
    sine = math.sin(origin_yaw)
    local_x = cosine * delta_x + sine * delta_y
    local_y = -sine * delta_x + cosine * delta_y
    return (
        int(math.floor(local_x / resolution)),
        int(math.floor(local_y / resolution)),
    )


def _oriented_grid_to_world(
    ix, iy, origin_x, origin_y, origin_yaw, resolution
):
    local_x = (ix + 0.5) * resolution
    local_y = (iy + 0.5) * resolution
    cosine = math.cos(origin_yaw)
    sine = math.sin(origin_yaw)
    return (
        origin_x + cosine * local_x - sine * local_y,
        origin_y + sine * local_x + cosine * local_y,
    )


def _nearest_inflation_exit(
    raw, inflated, width, height, start, max_radius_cells, occ_threshold,
    allow_unknown=False,
):
    """Return a raw-free grid path from an inflated start to free space.

    This is deliberately not a general collision override: traversal may cross
    inflation cells, but never a raw occupied/unknown cell.  Four-connected
    motion avoids corner cutting while the robot backs out of the margin.
    """
    sx, sy = start
    if not (0 <= sx < width and 0 <= sy < height):
        return None

    def raw_blocked(x, y):
        value = raw[y * width + x]
        if value < 0:
            return not allow_unknown
        return value >= occ_threshold

    def inflated_blocked(x, y):
        value = inflated[y * width + x]
        if value < 0:
            return not allow_unknown
        return value >= occ_threshold

    if raw_blocked(sx, sy):
        return None
    queue = deque([(sx, sy)])
    previous = {(sx, sy): None}
    while queue:
        x, y = queue.popleft()
        if not inflated_blocked(x, y):
            path = []
            current = (x, y)
            while current is not None:
                path.append(current)
                current = previous[current]
            path.reverse()
            return path
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if (nx, ny) in previous or raw_blocked(nx, ny):
                continue
            if math.hypot(nx - sx, ny - sy) > max_radius_cells:
                continue
            previous[(nx, ny)] = (x, y)
            queue.append((nx, ny))
    return None


def _trim_polyline_prefix(points, distance):
    """Remove a metric prefix and keep an interpolated boundary point."""
    points = [(float(x), float(y)) for x, y in points]
    distance = float(distance)
    if not points:
        return []
    if distance <= 0.0:
        return points
    remaining = distance
    for index in range(len(points) - 1):
        start = points[index]
        end = points[index + 1]
        length = _dist(start, end)
        if length <= 1.0e-9:
            continue
        if remaining < length:
            ratio = remaining / length
            boundary = (
                start[0] + ratio * (end[0] - start[0]),
                start[1] + ratio * (end[1] - start[1]),
            )
            return [boundary] + points[index + 1:]
        remaining -= length
    return []


def _clearance_field_cells(
    occupancy, width, height, occupied_threshold, allow_unknown=False
):
    """Approximate Euclidean distance to raw occupied/unknown map cells."""
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0 or len(occupancy) != width * height:
        raise ValueError("invalid occupancy dimensions for clearance field")
    blocked = [
        value >= int(occupied_threshold)
        or (value < 0 and not bool(allow_unknown))
        for value in occupancy
    ]
    distance = [0.0 if value else float("inf") for value in blocked]
    diagonal = math.sqrt(2.0)
    for y in range(height):
        for x in range(width):
            index = y * width + x
            if distance[index] == 0.0:
                continue
            candidates = [distance[index]]
            if x > 0:
                candidates.append(distance[index - 1] + 1.0)
            if y > 0:
                candidates.append(distance[index - width] + 1.0)
                if x > 0:
                    candidates.append(distance[index - width - 1] + diagonal)
                if x + 1 < width:
                    candidates.append(distance[index - width + 1] + diagonal)
            distance[index] = min(candidates)
    for y in range(height - 1, -1, -1):
        for x in range(width - 1, -1, -1):
            index = y * width + x
            if distance[index] == 0.0:
                continue
            candidates = [distance[index]]
            if x + 1 < width:
                candidates.append(distance[index + 1] + 1.0)
            if y + 1 < height:
                candidates.append(distance[index + width] + 1.0)
                if x > 0:
                    candidates.append(distance[index + width - 1] + diagonal)
                if x + 1 < width:
                    candidates.append(distance[index + width + 1] + diagonal)
            distance[index] = min(candidates)
    return distance

def _catmull_rom_centripetal(points, samples_per_seg=8, closed=False):
    if len(points)<2: return points[:]
    P=points[:]
    P=([P[-1]]+P+[P[0],P[1]]) if closed else ([P[0]]+P+[P[-1]])
    out=[]
    for i in range(1,len(P)-2):
        p0,p1,p2,p3=P[i-1],P[i],P[i+1],P[i+2]
        t0=0.0
        t1=t0+math.sqrt(_dist(p0,p1))
        t2=t1+math.sqrt(_dist(p1,p2))
        t3=t2+math.sqrt(_dist(p2,p3))
        if t1==t0 or t2==t1 or t3==t2:
            if not out or _dist(out[-1],p1)>1e-6: out.append(p1)
            if i==len(P)-3 and (not out or _dist(out[-1],p2)>1e-6): out.append(p2)
            continue
        for s in range(samples_per_seg):
            t=t1+(t2-t1)*s/float(samples_per_seg)
            A1=((t1-t)/(t1-t0))*p0[0]+((t-t0)/(t1-t0))*p1[0], ((t1-t)/(t1-t0))*p0[1]+((t-t0)/(t1-t0))*p1[1]
            A2=((t2-t)/(t2-t1))*p1[0]+((t-t1)/(t2-t1))*p2[0], ((t2-t)/(t2-t1))*p1[1]+((t-t1)/(t2-t1))*p2[1]
            A3=((t3-t)/(t3-t2))*p2[0]+((t-t2)/(t3-t2))*p3[0], ((t3-t)/(t3-t2))*p2[1]+((t-t2)/(t3-t2))*p3[1]
            B1=((t2-t)/(t2-t0))*A1[0]+((t-t0)/(t2-t0))*A2[0], ((t2-t)/(t2-t0))*A1[1]+((t-t0)/(t2-t0))*A2[1]
            B2=((t3-t)/(t3-t1))*A2[0]+((t-t1)/(t3-t1))*A3[0], ((t3-t)/(t3-t1))*A2[1]+((t-t1)/(t3-t1))*A3[1]
            C=((t2-t)/(t2-t1))*B1[0]+((t-t1)/(t2-t1))*B2[0], ((t2-t)/(t2-t1))*B1[1]+((t-t1)/(t2-t1))*B2[1]
            if not out or _dist(out[-1],C)>1e-6: out.append(C)
        if i==len(P)-3:
            if not out or _dist(out[-1],p2)>1e-6: out.append(p2)
    return out

class DijkstraPlanner(Node):
    def __init__(self):
        super().__init__('dijkstra_planner')
        self.declare_parameter('map_topic','/map')
        self.declare_parameter('odom_topic','/lidar_odometry/pose_fixed')
        self.declare_parameter('goal_topic','/g1pilot/goal')
        self.declare_parameter('path_topic','/g1pilot/path')
        self.declare_parameter('goal_reached_topic','/g1pilot/goal_reached')
        self.declare_parameter('cancel_topic','/g1pilot/cancel')
        self.declare_parameter('occ_threshold',50)
        self.declare_parameter('allow_diagonal',True)
        self.declare_parameter('straight_steps',50)
        self.declare_parameter('inflation_radius_m',0.40)
        self.declare_parameter('smooth_enable',True)
        self.declare_parameter('smooth_samples_per_segment',8)
        self.declare_parameter('smooth_closed',False)
        self.declare_parameter('simplify_min_dist',0.02)
        self.declare_parameter('shortcut_enable',True)
        self.declare_parameter('turn_cost_gain',2.0)
        self.declare_parameter('clearance_cost_radius_m',0.50)
        self.declare_parameter('clearance_cost_weight',6.0)
        self.declare_parameter('shortcut_min_clearance_m',0.25)
        self.declare_parameter('smooth_min_clearance_m',0.20)
        self.declare_parameter('replan_period',1.0)
        self.declare_parameter('map_replan_near_robot_ignore_distance_m',0.45)
        self.declare_parameter('allow_unknown',False)
        self.declare_parameter('allow_inflated_start_recovery',False)
        self.declare_parameter('inflated_start_recovery_max_distance_m',0.55)
        qos=QoSProfile(depth=10)
        map_qos=QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.sub_map=self.create_subscription(OccupancyGrid,self.get_parameter('map_topic').value,self.cb_map,map_qos)
        self.sub_odom=self.create_subscription(Odometry,self.get_parameter('odom_topic').value,self.cb_odom,qos)
        self.sub_goal=self.create_subscription(PoseStamped,self.get_parameter('goal_topic').value,self.cb_goal,qos)
        self.sub_goal_reached=self.create_subscription(
            Bool,self.get_parameter('goal_reached_topic').value,
            self.cb_goal_reached,qos)
        self.sub_cancel=self.create_subscription(
            Bool,self.get_parameter('cancel_topic').value,
            self.cb_cancel,qos)
        self.pub_path=self.create_publisher(Path,self.get_parameter('path_topic').value,qos)
        self.pub_inflated=self.create_publisher(OccupancyGrid,'/map_inflated',map_qos)
        self.map=None
        self.map_frame='map'
        self.res=self.ox=self.oy=self.origin_yaw=0.0
        self.w=self.h=0
        self.occ=[]; self.occ_inf=[]
        self.clearance_cells=[]
        self.inf_radius_cells=0
        self.have_pose=False
        self.px=self.py=self.pyaw=0.0
        self.goal=None
        self.path_valid=False
        self.active_path=[]
        self.map_dirty=False
        self.replan_timer=self.create_timer(
            float(self.get_parameter('replan_period').value), self.periodic_replan)
        self.tf_buffer=Buffer()
        self.tf_listener=TransformListener(self.tf_buffer,self)
        self.raw_pose=(0.0,0.0,0.0)
        self.raw_pose_frame=''
        self.last_tf_warning=0.0

    def cb_map(self,msg):
        new_map_frame=msg.header.frame_id or 'map'
        new_res=float(msg.info.resolution)
        new_ox=float(msg.info.origin.position.x)
        new_oy=float(msg.info.origin.position.y)
        orientation=msg.info.origin.orientation
        new_origin_yaw=yaw_from_quaternion(
            orientation.x,orientation.y,orientation.z,orientation.w)
        new_w=int(msg.info.width)
        new_h=int(msg.info.height)
        new_occ=list(msg.data)
        map_changed = not (
            self.map is not None
            and new_map_frame == self.map_frame
            and new_res == self.res
            and new_ox == self.ox
            and new_oy == self.oy
            and new_origin_yaw == self.origin_yaw
            and new_w == self.w
            and new_h == self.h
            and new_occ == self.occ
        )
        self.map=msg
        if not map_changed:
            # The operator console republishes a frozen/imported map so late
            # subscribers can receive it. Header timestamps are not a map
            # change and must not reset an active route once per second.
            return
        self.map_frame=new_map_frame
        self.res=new_res
        self.ox=new_ox
        self.oy=new_oy
        self.origin_yaw=new_origin_yaw
        self.w=new_w
        self.h=new_h
        self.occ=new_occ
        radius=float(self.get_parameter('inflation_radius_m').value)
        threshold=int(self.get_parameter('occ_threshold').value)
        self.inf_radius_cells=int(math.ceil(radius/self.res)) if self.res>0.0 else 0
        self.occ_inf=self.inflate_occupancy(
            self.occ,self.w,self.h,self.inf_radius_cells,threshold)
        self.clearance_cells=_clearance_field_cells(
            self.occ,self.w,self.h,threshold,
            bool(self.get_parameter('allow_unknown').value))
        inflated=OccupancyGrid()
        inflated.header=msg.header
        inflated.info=msg.info
        inflated.data=self.occ_inf
        self.pub_inflated.publish(inflated)
        self.map_dirty=True

    def cb_odom(self,msg):
        q=msg.pose.pose.orientation
        self.raw_pose=(
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y),
            yaw_from_quaternion(q.x,q.y,q.z,q.w))
        self.raw_pose_frame=msg.header.frame_id or self.map_frame
        self.have_pose=True

    def update_pose_in_map(self):
        if not self.have_pose:
            return False
        x,y,yaw=self.raw_pose
        if self.raw_pose_frame != self.map_frame:
            try:
                transform=self.tf_buffer.lookup_transform(
                    self.map_frame,self.raw_pose_frame,Time())
            except TransformException as exc:
                now=self.get_clock().now().nanoseconds/1.0e9
                if now-self.last_tf_warning>=1.0:
                    self.get_logger().warn(
                        f"Cannot transform {self.raw_pose_frame} to "
                        f"{self.map_frame}: {exc}")
                    self.last_tf_warning=now
                return False
            translation=transform.transform.translation
            rotation=transform.transform.rotation
            transform_yaw=yaw_from_quaternion(
                rotation.x,rotation.y,rotation.z,rotation.w)
            x,y,yaw=transform_planar_pose(
                x,y,yaw,float(translation.x),float(translation.y),transform_yaw)
        self.px,self.py,self.pyaw=x,y,yaw
        return True

    def cb_goal(self,msg):
        orientation=msg.pose.orientation
        goal_yaw=(
            yaw_from_quaternion(
                orientation.x,orientation.y,orientation.z,orientation.w)
            if quaternion_orientation_is_set(
                orientation.x,orientation.y,orientation.z,orientation.w)
            else None
        )
        self.goal=(float(msg.pose.position.x), float(msg.pose.position.y),
                   goal_yaw,msg.header.frame_id or 'map')
        self.path_valid=False
        self.plan_to_goal()

    def cb_goal_reached(self,msg):
        if msg.data and self.goal is not None:
            self.get_logger().info("Goal completion acknowledged; clearing goal.")
            self.goal=None
            self.path_valid=False
            self.active_path=[]
            self.map_dirty=False
            # Clearing only the planner's private state leaves nav2point with
            # its last non-empty Path. It can then re-enter arrival/final-yaw
            # handling indefinitely. Publish an explicit empty path as the
            # completion transaction, exactly as operator cancellation does.
            empty=Path()
            empty.header.stamp=self.get_clock().now().to_msg()
            empty.header.frame_id=self.map_frame
            self.pub_path.publish(empty)

    def cb_cancel(self,msg):
        if not msg.data:
            return
        self.goal=None
        self.path_valid=False
        self.active_path=[]
        self.map_dirty=False
        empty=Path()
        empty.header.stamp=self.get_clock().now().to_msg()
        empty.header.frame_id=self.map_frame
        self.pub_path.publish(empty)
        self.get_logger().warn("Navigation goal cancelled by operator.")

    def periodic_replan(self):
        if self.goal is None or not self.have_pose:
            return
        if self.map_dirty and self.path_valid and self.active_path:
            if self.remaining_active_path_is_clear():
                # Live SLAM changes cells around the moving robot on nearly
                # every update. Replacing a still-clear route can make the
                # inflated start cell reject the replan and publish an empty
                # path. Keep the validated route unless the updated map blocks
                # it beyond the area independently guarded by live LaserScan.
                self.map_dirty=False
                return
        if self.map_dirty or not self.path_valid:
            self.plan_to_goal()

    def remaining_active_path_is_clear(self):
        if not self.active_path or not self.update_pose_in_map():
            return False
        nearest=min(
            range(len(self.active_path)),
            key=lambda index: _dist(
                self.active_path[index],(self.px,self.py)),
        )
        route=[(self.px,self.py)]+self.active_path[nearest:]
        ignore_distance=float(self.get_parameter(
            'map_replan_near_robot_ignore_distance_m').value)
        if ignore_distance < 0.0:
            raise ValueError(
                'map_replan_near_robot_ignore_distance_m must be non-negative')
        remaining=_trim_polyline_prefix(route,ignore_distance)
        return not remaining or self.world_path_clear(remaining)

    def plan_to_goal(self):
        if not self.have_pose:
            self.get_logger().warn("No odom pose yet.")
            return
        if self.goal is None:
            return
        gx,gy,goal_yaw,goal_frame=self.goal
        self.map_dirty=False
        if self.map is None:
            self.reject_path("Map is not available; refusing an unchecked path.")
            return
        if goal_frame != self.map_frame:
            self.reject_path(
                f"Goal frame {goal_frame} does not match map frame "
                f"{self.map_frame}.")
            return
        if not self.update_pose_in_map():
            self.reject_path(
                "Robot pose cannot be transformed into the map frame.")
            return
        sx,sy=self.world_to_grid(self.px,self.py)
        gx_i,gy_i=self.world_to_grid(gx,gy)
        if not self.in_bounds(sx,sy):
            self.reject_path("Robot pose is outside the known map.")
            return
        if not self.in_bounds(gx_i,gy_i):
            self.reject_path("Goal is outside the known map.")
            return
        recovery_idx=[]
        if self.is_occ(sx,sy):
            if not bool(self.get_parameter(
                    'allow_inflated_start_recovery').value):
                self.reject_path("Robot pose lies in an obstacle, unknown area, or inflation layer.")
                return
            max_distance=float(self.get_parameter(
                'inflated_start_recovery_max_distance_m').value)
            max_cells=max(1,int(math.ceil(max_distance/self.res)))
            recovery_idx=_nearest_inflation_exit(
                self.occ,self.occ_inf,self.w,self.h,(sx,sy),max_cells,
                int(self.get_parameter('occ_threshold').value),
                bool(self.get_parameter('allow_unknown').value))
            if not recovery_idx:
                self.reject_path(
                    "Robot pose is not recoverable from the inflation layer "
                    "without crossing a raw obstacle or unknown cell.")
                return
            sx,sy=recovery_idx[-1]
            escape_distance=(len(recovery_idx)-1)*self.res
            self.get_logger().warn(
                f"Robot is inside inflation only; planning a bounded "
                f"{escape_distance:.2f} m exit before resuming the route.")
        if self.is_occ(gx_i,gy_i):
            self.reject_path("Goal lies in an obstacle, unknown area, or inflation layer.")
            return
        path_idx=self.astar((sx,sy,self.pyaw),(gx_i,gy_i))
        if not path_idx:
            self.reject_path("No collision-free path exists on the inflated map.")
            return
        pts=[self.grid_to_world(ix,iy) for ix,iy in path_idx]
        # A* searches grid-cell centers, but the navigation contract is
        # the exact map-frame pose entered by the operator.  Keep the grid for
        # collision search and restore the precise endpoint before smoothing.
        # The exact endpoint lies in the already validated free goal cell.
        pts[-1]=(gx,gy)
        pts=self.simplify_spacing(pts,0.02)
        pts=self.shortcut_path(pts)
        smoothed=_catmull_rom_centripetal(pts,8,False)
        if smoothed:
            smoothed[-1]=(gx,gy)
        smooth_clearance=float(self.get_parameter(
            'smooth_min_clearance_m').value)
        if smooth_clearance < 0.0:
            raise ValueError('smooth_min_clearance_m must be non-negative')
        if self.world_path_clear(smoothed,smooth_clearance):
            pts=smoothed
        elif not self.world_path_clear(pts):
            self.reject_path("Final path failed inflated-map collision validation.")
            return
        else:
            self.get_logger().warn(
                "Smoothing crossed the inflation layer; using the safe unsmoothed path.")
        if recovery_idx:
            recovery_pts=[self.grid_to_world(ix,iy) for ix,iy in recovery_idx]
            recovery_pts[0]=(self.px,self.py)
            # The recovery and regular plan share the last/first free cell.
            pts=recovery_pts[:-1]+pts
        self.publish_path(pts,self.map_frame,goal_yaw=goal_yaw)

    def reject_path(self,reason):
        self.get_logger().warn(reason)
        self.path_valid=False
        self.publish_path([],self.map_frame)

    def world_to_grid(self,x,y):
        return _world_to_oriented_grid(
            x,y,self.ox,self.oy,self.origin_yaw,self.res)
    def grid_to_world(self,ix,iy):
        return _oriented_grid_to_world(
            ix,iy,self.ox,self.oy,self.origin_yaw,self.res)
    def in_bounds(self,ix,iy): return 0<=ix<self.w and 0<=iy<self.h
    def is_occ(self,ix,iy):
        if not self.in_bounds(ix,iy):
            return True
        v=self.occ_inf[iy*self.w+ix]
        if v < 0:
            return not bool(self.get_parameter('allow_unknown').value)
        return v>=int(self.get_parameter('occ_threshold').value)

    def neighbors(self,ix,iy):
        n=[(-1,0,1.0),(1,0,1.0),(0,-1,1.0),(0,1,1.0)]
        if bool(self.get_parameter('allow_diagonal').value):
            rt2=math.sqrt(2)
            n+= [(-1,-1,rt2),(1,-1,rt2),(-1,1,rt2),(1,1,rt2)]
        for dx,dy,c in n:
            nx,ny=ix+dx,iy+dy
            if not self.in_bounds(nx,ny) or self.is_occ(nx,ny):
                continue
            if dx and dy and (
                self.is_occ(ix+dx,iy) or self.is_occ(ix,iy+dy)):
                continue
            yield nx,ny,c

    def astar(self,start,goal):
        sx,sy,syaw=start; gx,gy=goal
        # Turn cost depends on the direction used to enter a cell. Treat that
        # direction as part of the A* state instead of incorrectly merging all
        # headings at the same (x, y). The start sentinel uses the measured
        # robot yaw for only its first expansion.
        start_state=(sx,sy,0,0)
        g_score={start_state:0.0}
        previous={}
        state_yaw={start_state:float(syaw)}
        allow_diagonal=bool(self.get_parameter('allow_diagonal').value)
        start_h=_astar_grid_heuristic(
            sx,sy,gx,gy,allow_diagonal=allow_diagonal)
        sequence=0
        pq=[(start_h,start_h,sequence,start_state)]
        closed=set()
        goal_state=None
        k_turn=float(self.get_parameter('turn_cost_gain').value)
        clearance_radius=float(self.get_parameter(
            'clearance_cost_radius_m').value)
        clearance_weight=float(self.get_parameter(
            'clearance_cost_weight').value)
        if clearance_radius < 0.0 or clearance_weight < 0.0:
            raise ValueError('clearance cost radius/weight must be non-negative')
        expanded=0
        while pq:
            _f,_h,_sequence,state=heapq.heappop(pq)
            if state in closed:
                continue
            closed.add(state)
            expanded += 1
            x,y,_heading_x,_heading_y=state
            current_g=g_score[state]
            yaw_prev=state_yaw[state]
            if (x,y)==(gx,gy):
                goal_state=state
                break
            for nx,ny,c in self.neighbors(x,y):
                yaw_next=math.atan2(ny-y,nx-x)
                delta=abs(math.atan2(math.sin(yaw_next - yaw_prev), math.cos(yaw_next - yaw_prev)))
                turn_cost=1.0 + k_turn * delta
                clearance=self.cell_clearance_m(nx,ny)
                proximity=(
                    max(0.0,(clearance_radius-clearance)/clearance_radius)
                    if clearance_radius > 0.0 else 0.0)
                clearance_cost=1.0 + clearance_weight * proximity * proximity
                tentative_g=current_g + c * turn_cost * clearance_cost
                next_state=(nx,ny,nx-x,ny-y)
                if tentative_g + 1.0e-12 >= g_score.get(
                        next_state,float('inf')):
                    continue
                g_score[next_state]=tentative_g
                previous[next_state]=state
                state_yaw[next_state]=yaw_next
                heuristic=_astar_grid_heuristic(
                    nx,ny,gx,gy,allow_diagonal=allow_diagonal)
                sequence += 1
                heapq.heappush(
                    pq,
                    (tentative_g+heuristic,heuristic,sequence,next_state),
                )
        self.last_search_stats={
            'algorithm':'astar',
            'expanded_states':expanded,
            'discovered_states':len(g_score),
            'path_cost':(
                None if goal_state is None else float(g_score[goal_state])
            ),
        }
        if goal_state is None:
            return None
        path=[]; cur=goal_state
        while True:
            path.append((cur[0],cur[1]))
            if cur==start_state:
                break
            cur=previous[cur]
        path.reverse()
        return path

    def dijkstra(self,start,goal):
        """Compatibility alias; the runtime search implementation is A*."""
        return self.astar(start,goal)

    def publish_path(self,pts,frame_id,goal_yaw=None):
        self.path_valid=bool(pts)
        self.active_path=[(float(x),float(y)) for x,y in pts]
        path=Path()
        path.header=Header()
        path.header.stamp=self.get_clock().now().to_msg()
        path.header.frame_id=frame_id
        path.poses=[]
        prev_yaw=self.pyaw
        for i,(x,y) in enumerate(pts):
            p=PoseStamped()
            p.header=path.header
            p.pose.position.x=x; p.pose.position.y=y
            if i == len(pts)-1 and goal_yaw is None:
                # Preserve a position-only goal through nav_msgs/Path. A zero
                # quaternion is decoded by nav2point as no final-yaw request.
                p.pose.orientation.x = 0.0
                p.pose.orientation.y = 0.0
                p.pose.orientation.z = 0.0
                p.pose.orientation.w = 0.0
                path.poses.append(p)
                continue
            if i == len(pts)-1 and goal_yaw is not None:
                yaw=float(goal_yaw)
                prev_yaw=yaw
            elif i < len(pts)-1:
                nx,ny=pts[i+1]
                yaw=math.atan2(ny-y,nx-x)
                alpha=0.3
                yaw=prev_yaw+alpha*math.atan2(
                    math.sin(yaw-prev_yaw),math.cos(yaw-prev_yaw))
                prev_yaw=yaw
            else:
                yaw=prev_yaw
            p.pose.orientation.z=math.sin(yaw/2.0)
            p.pose.orientation.w=math.cos(yaw/2.0)
            path.poses.append(p)
        self.pub_path.publish(path)

    def line_points(self,sx,sy,gx,gy,frame_id):
        pts=[]
        for i in range(50+1):
            a=i/50.0
            x=(1-a)*sx+a*gx; y=(1-a)*sy+a*gy
            pts.append((x,y))
        return _catmull_rom_centripetal(pts,8,False)

    def inflate_occupancy(self,occ,w,h,r_cells,occ_th):
        if r_cells<=0: return occ[:]
        inflated=[0]*(w*h)
        occ_cells=[(i%w,i//w) for i,v in enumerate(occ) if v>=occ_th]
        for ox,oy in occ_cells:
            xmin=max(0,ox-r_cells); xmax=min(w-1,ox+r_cells)
            ymin=max(0,oy-r_cells); ymax=min(h-1,oy+r_cells)
            r2=r_cells*r_cells
            for y in range(ymin,ymax+1):
                dy=y-oy; dy2=dy*dy
                base=y*w
                for x in range(xmin,xmax+1):
                    dx=x-ox
                    if dx*dx+dy2<=r2:
                        inflated[base+x]=max(inflated[base+x],100)
        for i,v in enumerate(occ):
            if v < 0: inflated[i]=-1
        return inflated

    def simplify_spacing(self,pts,min_d):
        if not pts: return pts
        out=[pts[0]]
        for p in pts[1:]:
            if _dist(out[-1],p)>=min_d: out.append(p)
        if out[-1]!=pts[-1]: out.append(pts[-1])
        return out

    def shortcut_path(self,pts):
        if len(pts)<=2: return pts
        grid_pts=[self.world_to_grid(x,y) for x,y in pts]
        minimum_clearance=float(self.get_parameter(
            'shortcut_min_clearance_m').value)
        if minimum_clearance < 0.0:
            raise ValueError('shortcut_min_clearance_m must be non-negative')
        out=[pts[0]]; i=0
        while i<len(grid_pts)-1:
            j=len(grid_pts)-1
            while j>i+1 and not self.grid_line_clear(
                    grid_pts[i],grid_pts[j],minimum_clearance): j-=1
            out.append(pts[j]); i=j
        return out

    def world_path_clear(self,pts,minimum_clearance_m=0.0):
        if not pts:
            return False
        cells=[self.world_to_grid(x,y) for x,y in pts]
        if any(self.is_occ(x,y) for x,y in cells):
            return False
        return all(
            self.grid_line_clear(
                cells[i],cells[i+1],minimum_clearance_m)
            for i in range(len(cells)-1))

    def cell_clearance_m(self,x,y):
        if not self.in_bounds(x,y):
            return 0.0
        field=getattr(self,'clearance_cells',None)
        if not field:
            # Compatibility for a route created before the first map callback;
            # collision checks still use occ_inf independently.
            return float('inf')
        return float(field[y*self.w+x]) * float(self.res)

    def grid_line_clear(self,a,b,minimum_clearance_m=0.0):
        x0,y0=a; x1,y1=b
        dx=abs(x1-x0); dy=abs(y1-y0)
        sx=1 if x0<x1 else -1
        sy=1 if y0<y1 else -1
        err=dx-dy; x,y=x0,y0
        while True:
            if (not self.in_bounds(x,y) or self.is_occ(x,y)
                    or self.cell_clearance_m(x,y)
                    + 1.0e-9 < float(minimum_clearance_m)):
                return False
            if x==x1 and y==y1: break
            e2=2*err
            if e2>-dy: err-=dy; x+=sx
            if e2<dx: err+=dx; y+=sy
        return True

def main(args=None):
    rclpy.init(args=args)
    node=DijkstraPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            pass

if __name__=='__main__':
    main()
