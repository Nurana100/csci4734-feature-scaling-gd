# D5: Computational Cost Derivation

Let n be the number of samples and d be the number of features.

1. Standardization:
Mean (nd), standard deviation (2nd), and transformation (nd).
Total complexity: O(nd).

2. Min-max scaling:
Minimum (nd), maximum (nd), and transformation (nd).
Total complexity: O(nd).

3. Whitening:
Covariance computation: O(nd^2).
Eigendecomposition: O(d^3).
Building transformation matrix: O(d^3).
Data transformation: O(nd^2).
Total complexity: O(nd^2 + d^3).

4. Gradient descent:
One iteration requires approximately 4nd operations
due to two matrix-vector products.

5. Total computational cost:
Total cost = scaling cost + iterations * 4nd.

6. Break-even point for whitening:
Let k be the number of iterations saved.

4nd * k > nd^2 + d^3

Dividing by 4nd:

k > d/4 + d^2/(4n)

When n is much larger than d:

k > approximately d/4.

Therefore, under this approximate cost model, whitening
pays off when the number of iterations saved exceeds
approximately one-quarter of the number of features.
