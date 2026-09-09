import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/fq/BJHYZJ_FQ/navigation_handoff_packages/g1_hybrid_localization_handoff_20260814/install/g1_hybrid_localization'
