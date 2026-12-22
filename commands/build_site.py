"""Write the website as plain files, for `python -m lesnet.serve` or any static host.

    python -m commands.build_site --out www

Set LESNET_CHECK_AT to the address of the server that scores photos when the files are hosted somewhere else.
"""
import argparse
import os
import sys

from lesnet.site import build


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', default='dist/site')
    args = parser.parse_args(argv)
    build(args.out)
    sizes = [os.path.getsize(os.path.join(here, name)) for here, _, names in os.walk(args.out) for name in names]
    print(f'{args.out}: {len(sizes)} files, {sum(sizes) / 1e6:.1f} MB')
    return 0


if __name__ == '__main__':
    sys.exit(main())
