M3OT paper reproduction - run in order (inside the "ra3" conda environment)

Setup (once):
  conda create -n ra3 python=3.11 -y
  conda activate ra3
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  pip install ultralytics boxmot opencv-python pandas
  pip install git+https://github.com/JonathonLuiten/TrackEval.git

Edit ROOT and WORK in config.py, then:
  python 01_prepare_yolo.py      convert gt.txt -> YOLO (4 subsets)
  python 02_train_yolov8.py      YOLOv8-n, 300 ep, batch 32, Adam, lr 1e-3 (paper)
  python 03_track_boxmot.py      ByteTrack / OC-SORT / Deep OC-SORT / ImprAssoc on val
  python 04_eval_trackeval.py    HOTA / IDF1 / MOTA vs paper Table 4 and Table 5

Quick test first: set EPOCHS = 5 in config.py, run 01-04, then set back to 300
(delete WORK/runs_det before the full run, otherwise trained subsets are skipped).
