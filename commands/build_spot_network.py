"""Build LesNet's own network from nothing: fetch the photos, train, and pack it for the app (docs/own-model.md).

    python -m commands.build_spot_network photos                      # lists and fetches the openly licensed photos
    python -m commands.build_spot_network train NAME                  # scored on hospitals it never saw
    python -m commands.build_spot_network train fold0 --fold 0/3      # and 1/3, 2/3: each keeps a third of people out
    python -m commands.build_spot_network train final --final         # learns from everyone
    python -m commands.build_spot_network ship final fold0 fold1 fold2 --objects DIR --out models/spot/spot-N

Needs an NVIDIA card with 8 GB and `pip install -e ".[spot]"`. One run of 1,800 steps takes about ten minutes.
"""
import argparse
import os
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default='data/spot', help='where the photos are kept')
    parser.add_argument('--runs', default='artifacts/spot', help='where trained networks are kept')
    jobs = parser.add_subparsers(dest='job', required=True)
    jobs.add_parser('photos')
    train = jobs.add_parser('train')
    train.add_argument('name')
    train.add_argument('--fold', default='', metavar='I/K', help='keep out one K-th of the people in val and clinic2')
    train.add_argument('--final', action='store_true', help='learn from every openly licensed photo')
    train.add_argument('--steps', type=int, default=1800)
    train.add_argument('--seeds', type=int, nargs='+', default=[0], help='one run each, averaged into one network')
    ship = jobs.add_parser('ship')
    ship.add_argument('name')
    ship.add_argument('folds', nargs='+', help='runs that kept people aside; the cut-offs come from those people')
    ship.add_argument('--objects', required=True, help='folder of everyday photos (Caltech 101, CC BY 4.0)')
    ship.add_argument('--out', required=True, help='models/spot/VERSION')
    args = parser.parse_args(argv)

    if args.job == 'photos':
        from lesnet.spotnet import archive
        archive.build(args.data)
        return 0
    from lesnet.spotnet.photos import Photos
    from lesnet.spotnet.train import load, run
    photos = Photos(args.data)
    if args.job == 'train':
        run(photos, args.runs, args.name, fold=args.fold, final=args.final, seeds=args.seeds, steps=args.steps)
        return 0
    import numpy as np

    from lesnet.spotnet.ship import files
    from lesnet.spotnet.ship import ship as pack
    aside = {}
    for fold in args.folds:
        kept = np.load(os.path.join(args.runs, f'{fold}-aside.npz'))
        aside.update(zip(kept['id'].tolist(), kept['y']))
    model, saved = load(os.path.join(args.runs, args.name + '.pt'))
    pack(model, photos, aside, files(args.objects), args.out, saved['size'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
