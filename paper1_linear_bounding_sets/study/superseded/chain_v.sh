cd /home/user/study
python3 vsearch.py case_illinois200 ACTIVSg200 linearized 0.8,1.0 0.005,0.01,0.02,0.05,0.1 > log_v200.txt 2>&1
python3 vsearch.py case1354pegase PEGASE1354 linearized 0.8,1.0 0.005,0.01,0.02,0.05 > log_v1354.txt 2>&1
python3 vsearch.py /home/user/dl/case_ACTIVSg2000.m ACTIVSg2000 linearized 0.8,1.0 0.01,0.02 > log_v2000.txt 2>&1
python3 vsearch.py case2869pegase PEGASE2869 linearized 1.0 0.01,0.02 > log_v2869.txt 2>&1
