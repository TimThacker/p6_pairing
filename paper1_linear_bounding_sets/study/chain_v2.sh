cd /home/user/study
python3 vdec.py case118 0.8,1.0 0.005,0.01,0.02,0.05 > log_d118.txt 2>&1
python3 vdec.py case_illinois200 0.8,1.0 0.01,0.02 > log_d200.txt 2>&1
python3 vsearch.py case_illinois200 ACTIVSg200 linearized 0.8,1.0 0.005,0.01,0.02,0.05 > log_v200.txt 2>&1
python3 vdec.py case1354pegase 1.0 0.01,0.02 > log_d1354.txt 2>&1
python3 vsearch.py case1354pegase PEGASE1354 linearized 1.0 0.01,0.02 > log_v1354.txt 2>&1
python3 vdec.py /home/user/dl/case_ACTIVSg2000.m 1.0 0.02 > log_d2000.txt 2>&1
python3 vsearch.py /home/user/dl/case_ACTIVSg2000.m ACTIVSg2000 linearized 1.0 0.02 > log_v2000.txt 2>&1
python3 vdec.py case2869pegase 1.0 0.02 > log_d2869.txt 2>&1
python3 vsearch.py case2869pegase PEGASE2869 linearized 1.0 0.02 > log_v2869.txt 2>&1
echo DONE > chain_v2.done
