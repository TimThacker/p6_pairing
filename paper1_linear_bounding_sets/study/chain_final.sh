cd /home/user/study
python3 kt_filter.py case2869pegase 0.8 > log_kt2869.txt 2>&1
python3 native_study.py /home/user/dl/case_ACTIVSg2000.m ACTIVSg2000 1.0,1.1 > log_nat2000.txt 2>&1
python3 native_study.py case_illinois200 ACTIVSg200 1.0,1.1,1.2 > log_nat200.txt 2>&1
