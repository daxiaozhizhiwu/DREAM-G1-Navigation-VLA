import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/fq/BJHYZJ_FQ/navigation_handoff_packages/G1建图导航交接包_20260813/runtime/g1pilot_ros/install-humble/g1pilot'
