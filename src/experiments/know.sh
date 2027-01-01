go(){ b=k.$1.$2.bin; echo "#### $1 layers $2"; ../work/diagonal train $1.tsv $b --layers $2 --steps 12000 --report 1000; echo "== on the 20k test items"; ../work/diagonal eval wiki20k.tsv $b; }
go wiki20k 0; go wiki80k 0; go wiki80k 2; echo ALLDONE
