python3 - <<'P'
s=open('ellipsoid.cpp').read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
r('namespace rv = std::views;','namespace rv = std::views;\ninline double X(const char*n,double d){auto*e=getenv(n);return e?atof(e):d;}\ninline const int Ablate = int(X("ABL",0));')
r('        for (T& d : z.diag) d = Floor + softplus(d);\n','        for (T& d : z.diag) d = Floor + softplus(d);\n        if (Ablate) z.axes = {};\n        if (Ablate == 2) z.diag.fill(T(.3));\n')
r('raw_grad[Dim + i] *= sigmoid(raw[Dim + i]);','raw_grad[Dim + i] *= Ablate == 2 ? 0 : sigmoid(raw[Dim + i]);\n        if (Ablate) std::fill_n(raw_grad + 2 * Dim, Dim * Axes, T(0));')
import re
s=re.sub(r'static constexpr float Hidden = [^;]*;','inline static const float Hidden = X("HID",.1);',s)

s=re.sub(r'table = slot\(c.vocab, w, ([.\d]+)f\)',r'table = slot(c.vocab, w, X("E",\1))',s)

a='    const auto z = embed_all(pool, model, batch);\n\n    struct Outcome'
r(a,'    if (auto* d = getenv("DUMP")) { std::ofstream f(d); for (std::size_t i=0,at=0;i<batch.ends.size();at=batch.ends[i++]) f<<model.tokenizer.decode(std::span(batch.ids).subspan(at,batch.ends[i]-at))<<"\\n"; }\n'+a)
open('exp.cpp','w').write(s)
P
bash build.sh exp.cpp exp
