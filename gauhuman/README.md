# GauHuman

```
python -m venv gauhuman-venv
source gauhuman-venv/bin/activate
pip install -r requirements.txt
python setup_gauhuman.py --smplx /path/to/SMPLX_NEUTRAL.npz
```

```
POSE_EVAL=../pose_eval
RUN=practice_01
python run_gauhuman.py --gvhmr-dir $POSE_EVAL/GVHMR/outputs/$RUN/teacher --name ${RUN}_teacher
python run_gauhuman.py --gvhmr-dir $POSE_EVAL/GVHMR/outputs/$RUN/student --grade-dir $POSE_EVAL/results/$RUN --name ${RUN}_student
python run_together.py --teacher ${RUN}_teacher --student ${RUN}_student --grade-dir $POSE_EVAL/results/$RUN
```
