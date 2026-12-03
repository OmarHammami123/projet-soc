# Mini-Projet 5 — compilation de la FFT 8 points avec Verilator
#   make -f fft8.mk        -> lint + compile le simulateur obj_dir/Vfft8
#   make -f fft8.mk lint   -> vérification statique seule
#   make -f fft8.mk test   -> trame d'exemple (impulsion) + trace VCD
#   make -f fft8.mk clean
VERILATOR ?= verilator
HDL       := ../hdl/fft8.v

all: obj_dir/Vfft8

lint:
	$(VERILATOR) --lint-only -Wall $(HDL) --top-module fft8

obj_dir/Vfft8: $(HDL) tb_fft8.cpp
	$(VERILATOR) -Wall --cc --exe --build -j 0 --trace -O2 \
	    --top-module fft8 $(HDL) tb_fft8.cpp -o Vfft8

test: obj_dir/Vfft8
	@printf '16384 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n0 16384 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n' > impulse.txt
	./obj_dir/Vfft8 impulse.txt impulse_out.txt fft8.vcd
	@cat impulse_out.txt

clean:
	rm -rf obj_dir *.vcd impulse*.txt

.PHONY: all lint test clean
