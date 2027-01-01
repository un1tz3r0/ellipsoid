A="train ../data/train.txt"
C="--heads 4 --width 128 --rate 5e-3 --steps 3000 --report 500"
echo "layers 0"; ./exp $A l0.bin $C --layers 0
echo "layers 2"; R=.001 HID=.05 ./exp $A l2.bin $C --layers 2
