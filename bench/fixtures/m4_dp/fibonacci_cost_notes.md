# Study notes: what recursion costs when it repeats work

*Fixture document written for the M4 acceptance test. It states computed facts about the Fibonacci recurrence; it is not an excerpt of any lecture.*

## Naive recursion

Define F(0) = 0, F(1) = 1 and F(n) = F(n-1) + F(n-2). Computing F(n) by the plain recursive definition makes C(n) calls in total, where C(0) = C(1) = 1 and C(n) = C(n-1) + C(n-2) + 1. Solving the recurrence gives C(n) = 2 F(n+1) - 1. For n = 40 the plain recursion therefore makes 331,160,281 calls, because F(41) = 165,580,141. The running time grows exponentially in n.

## Memoized recursion

With memoization, computing F(40) takes 39 additions in total, and the running time is linear in n. The price is the memory for the n intermediate values.

## Remark on bottom-up order

The same 39 additions are performed when the table is filled bottom-up from F(2) to F(40), without any recursion at all.
