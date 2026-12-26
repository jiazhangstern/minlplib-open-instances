# bash mk.sh OUT [portable]   first form: processor with AVX-512; second form: any processor, with plain loops and a second program for the bound
if [ "$2" = portable ]; then ${CXX:-c++} -std=c++17 -O3 -c portable/mycert.cpp -o cert.o && ${CXX:-c++} -std=c++17 -Ofast -I portable tree.cpp cert.o -o $1 -lpthread -w
else g++ -std=c++17 -O3 -march=native -c cert.cpp -o cert.o && g++ -std=c++17 -Ofast -march=native -mprefer-vector-width=512 tree.cpp cert.o -o $1 -lpthread; fi
