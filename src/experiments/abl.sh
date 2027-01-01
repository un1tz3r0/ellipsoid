for a in 0 1 2; do echo "== ablation $a"; ABL=$a ./exp train ../data/train.txt abl$a.bin --width 128 --heads 4 --layers 2 --steps 2500 --report 250 --rate 2e-3; done
