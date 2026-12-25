# Study notes: merge sort levels

*Fixture document (unrelated distractor for the M4 acceptance test).*

Merge sort halves the array until single elements remain. For an array of 128 elements there are 7 levels of splitting, and merging two sorted halves takes linear time at every level, so the total work is proportional to n log n. A stable merge keeps equal keys in their original order.
