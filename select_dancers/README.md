# Select dancer

```
conda activate gvhmr
SAM2_BUILD_CUDA=0 pip install --no-build-isolation -r requirements.txt
```

```
POSE_EVAL=../pose_eval
RUN=practice_01
VIDEO=$POSE_EVAL/videos/$RUN/group.mp4
OUT=$POSE_EVAL/GVHMR/outputs/$RUN
python select_dancer.py find $VIDEO
python select_dancer.py pick $VIDEO --output $OUT --teacher 1
python select_dancer.py pick $VIDEO --output $OUT --student 3
python select_dancer.py pick $VIDEO --output $OUT --teacher 1 --student 3
```
