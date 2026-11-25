"""Convert the G1 MJCF (data/g1_description/g1_29dof.xml) to USD with Isaac Sim's standalone MJCF importer (no Kit).

Writes data/g1_usd. Usage: .venv/bin/python scripts/setup/mjcf_to_usd.py
"""

import os

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")


def main():
    # the USD plugins of Isaac Sim's standalone MJCF importer, registered before the importer loads
    from pxr import Plug  # isort: skip
    import isaacsim.asset.importer.utils.impl as importer_utils  # isort: skip

    Plug.Registry().RegisterPlugins(os.path.join(os.path.dirname(importer_utils.__file__), "schemas"))
    from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig

    src = os.path.normpath(os.path.join(DATA, "g1_description", "g1_29dof.xml"))
    dst = os.path.normpath(os.path.join(DATA, "g1_usd"))
    print(MJCFImporter(MJCFImporterConfig(mjcf_path=src, usd_path=dst)).import_mjcf())


if __name__ == "__main__":
    main()
