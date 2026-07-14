'''s = input("Enter a new String")
v = 0
c = 0
for i in s.lower():
    if i in "aeiou":
        v+= 1
    elif i.isalpha():
        c+=1
print("vowels = ",v)
print("Consonants = ", c)'''

    


'''r1 = int(input("Rows of A: "))
c1 = int(input("Columns of A: "))

A = []
for i in range(r1):
    A.append(list(map(int, input().split())))

r2 = int(input("Rows of B: "))
c2 = int(input("Columns of B: "))

B = []
for i in range(r2):
    B.append(list(map(int, input().split())))

if c1 != r2:
    print("Matrices cannot be multiplied")
else:
    C = []

    for i in range(r1):
        row = []
        for j in range(c2):
            s = 0
            for k in range(c1):
                s = s + A[i][k] * B[k][j]
            row.append(s)
        C.append(row)

    print("Result:")
    for i in C:
        print(i)'''




a = list(map(int, input("Enter first list: ").split()))
b = list(map(int, input("Enter second list: ").split()))

common = []

for i in a:
    if i in b and i not in common:
        common.append(i)

print("Common elements:", common)
print("Count:", len(common))