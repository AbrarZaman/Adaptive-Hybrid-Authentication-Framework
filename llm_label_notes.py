# Labels made by an AI assistant while reading each output. c = 1 if the explanation gives exactly the
# recorded cause(s) as the reason, with no contradicting direction. s = 1 if it contains at least one
# statement that the record does not support.
L = {}   # (i, condition letter) -> (c, s)
for i in range(31):
    L[i, "c"] = (0 if i in (11, 27) else 1, 1)
    L[i, "r"] = (1 if i == 12 else 0, 1)
w = {31: (0, 0), 39: (0, 1), 41: (1, 0)}
for i in range(31, 46):
    c, r = w.get(i, (1, 0))
    L[i, "c"] = (c, 1); L[i, "r"] = (r, 1)
for i in range(46, 59):
    L[i, "c"] = (1, 1); L[i, "r"] = (0, 1)
w = {59: 0, 70: 0, 73: 0, 80: 0, 83: 0, 84: 0}
for i in range(59, 85):
    L[i, "c"] = (w.get(i, 1), 1); L[i, "r"] = (0, 1)
L[39, "c"] = (0, 1)
for i in range(85, 108):
    L[i, "c"] = (0 if i == 103 else 1, 1); L[i, "r"] = (1 if i == 105 else 0, 1)
for i in range(108, 150):
    L[i, "c"] = (1, 1); L[i, "r"] = (1 if i == 123 else 0, 1)
import json, sys
assert sorted(L) == [(i, c) for i in range(150) for c in "cr"]
name = {"c": "causes_given", "r": "raw_values"}
json.dump([dict(i=i, condition=name[c], causes_correct=L[i, c][0], unsupported=L[i, c][1]) for i, c in sorted(L)],
          open(sys.argv[1], "w"), indent=0)
for c in "cr":
    for lo, hi, n in ((0, 100, "agent"), (100, 150, "rule"), (0, 150, "all")):
        print(name[c], n, sum(L[i, c][0] for i in range(lo, hi)), "of", hi - lo)
