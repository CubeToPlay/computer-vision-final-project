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

```
FLOW=$POSE_EVAL/results/pipeline/flowhmr
python run_gauhuman.py --flowhmr $FLOW/teacher_smplx.npz --name ${RUN}_teacher_flowhmr
python run_gauhuman.py --flowhmr $FLOW/student_smplx.npz --grade-dir $FLOW --name ${RUN}_student_flowhmr
python run_together.py --teacher ${RUN}_teacher_flowhmr --student ${RUN}_student_flowhmr --grade-dir $FLOW
```
