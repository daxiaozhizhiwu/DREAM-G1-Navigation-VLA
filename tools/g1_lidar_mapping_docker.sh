#!/usr/bin/env bash
set -euo pipefail

# Run this script on the G1. It starts only the MID-360 mapping chain and never
# invokes locomotion, navigation, follow, arm, or whole-body control services.

ACTION="${1:-status}"
IMAGE="${G1_NAV_IMAGE:-ccr.ccs.tencentyun.com/robot_navigation/ros2-humble-g1-navigation:v1.8.0}"
OUTPUT_DIR="${G1_LIDAR_OUTPUT_DIR:-/home/dev/g1_lidar_export}"
EXPORTER="${G1_LIDAR_EXPORTER:-/home/dev/g1_occupancy_grid_exporter.py}"
HTTP_PORT="${G1_LIDAR_HTTP_PORT:-8766}"
OCCUPANCY_MIN_Z="${G1_LIDAR_OCCUPANCY_MIN_Z:--0.25}"
OCCUPANCY_MAX_Z="${G1_LIDAR_OCCUPANCY_MAX_Z:-0.45}"
SENSOR_MAX_RANGE="${G1_LIDAR_MAX_RANGE_M:-8.0}"

DRIVER_CONTAINER=dream_lidar_driver
SLAM_CONTAINER=dream_lidar_slam
GRID_CONTAINER=dream_lidar_grid

docker_rm() {
  sudo docker rm -f "$1" >/dev/null 2>&1 || true
}

stop_all() {
  docker_rm "$GRID_CONTAINER"
  docker_rm "$SLAM_CONTAINER"
  docker_rm "$DRIVER_CONTAINER"
  pkill -f "g1_occupancy_grid_exporter.py.*${OUTPUT_DIR}" >/dev/null 2>&1 || true
  pkill -f "http.server ${HTTP_PORT}.*${OUTPUT_DIR}" >/dev/null 2>&1 || true
}

status_all() {
  sudo docker ps -a --filter "name=dream_lidar_" \
    --format 'table {{.Names}}\t{{.Status}}'
  pgrep -af "g1_occupancy_grid_exporter.py.*${OUTPUT_DIR}" || true
  pgrep -af "http.server ${HTTP_PORT}.*${OUTPUT_DIR}" || true
  if [[ -f "${OUTPUT_DIR}/lidar_nav_map_latest.json" ]]; then
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print({k:d.get(k) for k in ("width","height","resolution_m","robot_xyt","pose_valid","pose_age_sec","map_updated_at")})' \
      "${OUTPUT_DIR}/lidar_nav_map_latest.json"
  fi
}

start_all() {
  # Validate the staged perception-only runtime before stopping any container.
  for file in /home/dev/faster_lio_mid360_g1_nx.yaml /home/dev/g1_lio_latest_input.py; do
    [[ -r "$file" ]] || { echo "Missing staged latency fix: $file" >&2; return 2; }
  done
  stop_all
  mkdir -p "$OUTPUT_DIR"

  sudo docker run -d --name "$DRIVER_CONTAINER" --network host --privileged \
    --entrypoint /bin/bash \
    -v /home/unitree:/home/unitree \
    -v /usr/local/lib:/usr/local/lib:ro \
    "$IMAGE" -lc '
      source /opt/ros/humble/setup.bash
      source /home/unitree/g1robot/install/setup.bash
      export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
      export ROS_DOMAIN_ID=50 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DISABLE_DAEMON=1
      export CYCLONEDDS_URI="<CycloneDDS><Domain><General><AllowMulticast>spdp</AllowMulticast><Interfaces><NetworkInterface name=\"eth10\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"
      exec ros2 launch livox_ros_driver2 msg_MID360_launch.py
    ' >/dev/null

  sleep 5

  sudo docker run -d --name "$SLAM_CONTAINER" --network host --privileged \
    --entrypoint /bin/bash \
    -v /home/unitree:/home/unitree \
    -v /home/dev/faster_lio_mid360_g1_nx.yaml:/tmp/faster_lio_mid360_g1_nx.yaml:ro \
    -v /home/dev/g1_lio_latest_input.py:/tmp/g1_lio_latest_input.py:ro \
    -v /usr/lib/aarch64-linux-gnu/nvidia:/usr/lib/aarch64-linux-gnu/nvidia:ro \
    "$IMAGE" -lc '
      source /opt/ros/humble/setup.bash
      source /home/unitree/g1robot/install/setup.bash
      source /home/unitree/RobotAlgorithmGen1/install/setup.bash
      export ROS_DOMAIN_ID=50 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DISABLE_DAEMON=1
      export CYCLONEDDS_URI="<CycloneDDS><Domain><General><AllowMulticast>spdp</AllowMulticast><Interfaces><NetworkInterface name=\"eth10\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"
      faster_lio_config="$(ros2 pkg prefix faster_lio)/share/faster_lio/config/mid360.yaml"
      cp /tmp/faster_lio_mid360_g1_nx.yaml "$faster_lio_config"
      sed -i "s|lid_topic: .*|lid_topic: \"/g1_lio/lidar_latest\"|" "$faster_lio_config"
      python3 -u /tmp/g1_lio_latest_input.py &
      ros2 run tf2_ros static_transform_publisher \
        -0.0039635 0 0.844 0 0 0 \
        dummy torso_link &
      ros2 run tf2_ros static_transform_publisher \
        0.0002835 0.00003 0.40618 3.14159 0.0401425728 0 \
        torso_link mid360_real_frame &
      exec ros2 launch faster_lio mapping_mid360.launch.py rviz:=false
    ' >/dev/null

  sleep 8

  sudo docker run -d --name "$GRID_CONTAINER" --network host --privileged \
    --entrypoint /bin/bash \
    -v /home/unitree:/home/unitree \
    -v /usr/local/lib:/usr/local/lib:ro \
    -e OCCUPANCY_MIN_Z="$OCCUPANCY_MIN_Z" \
    -e OCCUPANCY_MAX_Z="$OCCUPANCY_MAX_Z" \
    -e SENSOR_MAX_RANGE="$SENSOR_MAX_RANGE" \
    "$IMAGE" -lc '
      source /opt/ros/humble/setup.bash
      source /home/unitree/RobotAlgorithmGen1/install/setup.bash
      export ROS_DOMAIN_ID=50 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DISABLE_DAEMON=1
      export CYCLONEDDS_URI="<CycloneDDS><Domain><General><AllowMulticast>spdp</AllowMulticast><Interfaces><NetworkInterface name=\"eth10\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"
      exec ros2 run octomap_server octomap_server_node --ros-args \
        -p frame_id:=map \
        -p point_cloud_min_z:=-0.60 -p point_cloud_max_z:=1.50 \
        -p occupancy_min_z:=${OCCUPANCY_MIN_Z} -p occupancy_max_z:=${OCCUPANCY_MAX_Z} \
        -p use_height_map:=false \
        -p sensor_model.max_range:=${SENSOR_MAX_RANGE} -p sensor_model.min_range:=0.30 \
        -p sensor_model.miss:=0.40 -p sensor_model.hit:=0.70 \
        -p resolution:=0.05 -p compress_map:=true \
        -p publish_free_space:=true -p latch:=true -p publish_duration:=1.0 \
        -p filter_ground_plane:=false -p filter_speckles:=true \
        -p base_frame_id:=mid360_real_frame \
        -r cloud_in:=/cloud_registered \
        -r projected_map:=/g1_lidar_slam/map
    ' >/dev/null

  if [[ ! -f "$EXPORTER" ]]; then
    echo "Missing exporter: $EXPORTER" >&2
    echo "Copy DREAM/tools/g1_occupancy_grid_exporter.py to that path." >&2
    exit 2
  fi

  set +u
  source /opt/ros/humble/setup.bash
  set -u
  export ROS_DOMAIN_ID=50 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DISABLE_DAEMON=1
  export CYCLONEDDS_URI='<CycloneDDS><Domain><General><AllowMulticast>spdp</AllowMulticast><Interfaces><NetworkInterface name="eth10" multicast="default"/></Interfaces></General></Domain></CycloneDDS>'
  nohup /usr/bin/python3 "$EXPORTER" \
    --map-topic /g1_lidar_slam/map \
    --odom-topic /localization/odom \
    --map-frame map \
    --base-frame mid360_real_frame \
    --output-dir "$OUTPUT_DIR" \
    --output-prefix lidar_nav_map_latest \
    --pose-hz 2 \
    --pose-stale-sec 2 \
    >"${OUTPUT_DIR}/exporter.log" 2>&1 &

  nohup python3 -m http.server "$HTTP_PORT" --bind 0.0.0.0 --directory "$OUTPUT_DIR" \
    >"${OUTPUT_DIR}/http.log" 2>&1 &

  sleep 5
  status_all
  wifi_ip="$(
    ip -4 route get 1.1.1.1 2>/dev/null \
      | awk '{for (i=1; i<=NF; i++) if ($i == "src" && i < NF) {print $(i+1); exit}}'
  )"
  echo "LiDAR map URL: http://${wifi_ip:-<G1_WIFI_IP>}:${HTTP_PORT}/lidar_nav_map_latest.pgm"
}

case "$ACTION" in
  start) start_all ;;
  stop) stop_all ;;
  restart) start_all ;;
  status) status_all ;;
  logs)
    sudo docker logs --tail 80 "$SLAM_CONTAINER"
    sudo docker logs --tail 80 "$GRID_CONTAINER"
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs}" >&2
    exit 2
    ;;
esac
