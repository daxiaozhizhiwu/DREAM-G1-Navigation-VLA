# PBD-AG Security and Robot Safety

## Reporting

Please report security issues privately to the maintainer instead of opening a public issue containing credentials, robot network details or site data.

## Real-robot warning

This repository contains interfaces capable of commanding a real robot when combined with external controllers. Before real operation:

- verify the exact robot and controller ownership;
- keep a trained physical E-stop operator present;
- use a support rig during initialization;
- review maps, transforms, robot radius and goals;
- never bypass localization, obstacle or feedback freshness gates;
- never run navigation and VLA action publishers simultaneously;
- do not treat a software stop as a replacement for physical protection.

All credentials must be supplied through environment variables or local secret stores. Never commit API keys, passwords, private keys, robot serial numbers, raw sensor captures, personal documents or unreviewed/private site maps.
