# Mini-Projet 5 — compilation de la FFT 8 points avec Verilator
#   make -f fft8.mk        -> lint + compile le simulateur obj_dir/Vfft8
#   make -f fft8.mk lint   -> vérification statique seule
#   make -f fft8.mk wave   -> chronogramme complet de 16 trames (demo.vcd) + ouvre GTKWave
#   make -f fft8.mk test   -> trame d'exemple (impulsion) + trace VCD
#   make -f fft8.mk clean
VERILATOR ?= verilator
HDL       := ../hdl/fft8.v

# Windows (MSYS2/MinGW) : -O2 au lieu de -Os pour verilated.cpp et édition de liens
# statique, pour contourner les références std::string manquantes de GCC 16 / libstdc++
# (bonus : Vfft8.exe n'a plus besoin des DLL de MSYS2 dans le PATH).
ifeq ($(OS),Windows_NT)
WINFLAGS  := -MAKEFLAGS "OPT_GLOBAL=-O2" -LDFLAGS -static
endif

all: obj_dir/Vfft8

lint:
	$(VERILATOR) --lint-only -Wall $(HDL) --top-module fft8

obj_dir/Vfft8: $(HDL) tb_fft8.cpp
	$(VERILATOR) -Wall --cc --exe --build -j 0 --trace -O2 \
	    --top-module fft8 $(WINFLAGS) $(HDL) tb_fft8.cpp -o Vfft8

test: obj_dir/Vfft8
	@printf '16384 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n0 16384 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n' > impulse.txt
	./obj_dir/Vfft8 impulse.txt impulse_out.txt fft8.vcd
	@cat impulse_out.txt

wave: obj_dir/Vfft8
	./obj_dir/Vfft8 demo_in.txt demo_out.txt demo.vcd
	gtkwave demo.vcd demo.gtkw &

clean:
	rm -rf obj_dir *.vcd impulse*.txt demo_out.txt

.PHONY: all lint test wave clean
