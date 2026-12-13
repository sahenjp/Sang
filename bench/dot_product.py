def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


n = 10000000
a = [i % 17 for i in range(n)]
b = [i % 23 for i in range(n)]
print(dot(a, b))
