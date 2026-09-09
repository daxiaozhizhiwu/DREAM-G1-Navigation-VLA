import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/fq/BJHYZJ_FQ/navigation_handoff_packages/G1建图导航交接包_20260813/supplements/external_navigation_interface_from_194_20260813/install-humble/g1_external_navigation'
