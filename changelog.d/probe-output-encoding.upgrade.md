* A probe that reads NUL separated output, such as `/proc/<pid>/environ`, now needs one more line in its
  `[[probe]]` entry: `encoding = "nul-separated"`. Without it each of its observations is refused and
  nothing is recorded. Other entries need no change, and keep their definition digest.
