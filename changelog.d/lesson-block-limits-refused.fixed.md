* `recall.lessons.task_lessons` refuses a `max_rules` or `max_cases` that is negative, a boolean or
  not an integer with a `ValueError` that names the parameter, also when no hit has verdict `ok`.
  Before, `-1` served every entry but the last, more than `0` did. `None`, which happened to mean no
  limit, is now refused too. `0` still gives an empty block.
