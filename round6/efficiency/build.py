from pathlib import Path
import subprocess
P=Path(__file__).resolve().parent
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(P/'merge.cpp'),'-o',str(P/'libmerge.so')],check=True)
print('compiled',P/'libmerge.so')
