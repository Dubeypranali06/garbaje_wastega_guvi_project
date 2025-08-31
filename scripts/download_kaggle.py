
import argparse, os, subprocess, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, help="Kaggle dataset slug, e.g., 'garythung/trashnet'")
    ap.add_argument('--to', default='data/raw', help='Destination directory')
    args = ap.parse_args()

    os.makedirs(args.to, exist_ok=True)
    cmd = ['kaggle', 'datasets', 'download', '-d', args.dataset, '-p', args.to, '--unzip']
    print("Running:", " ".join(cmd))
    try:
        subprocess.check_call(cmd)
        print("Download complete. If the archive created nested folders, move the class folders under data/raw/.")
    except subprocess.CalledProcessError as e:
        print("Error running Kaggle CLI. Ensure kaggle is installed and authenticated (kaggle.json).")
        sys.exit(1)

if __name__ == '__main__':
    main()
