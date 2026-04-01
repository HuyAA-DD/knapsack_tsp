# 🧠 Multitask Optimization: Knapsack & TSP using MFEA

## 1. Problem Definition

### 1.1 Tasks

Giải đồng thời hai bài toán tối ưu:

* **Task 1:** 0-1 Knapsack Problem (12-D)
* **Task 2:** Travelling Salesman Problem (6-D, không yêu cầu chu trình)

---

### 1.2 Input

#### Task 1 – Knapsack

* Số lượng vật phẩm:  ( n = 12 ) 
* Trọng lượng: ( w_i ), ( i = 1..12 ) 
* Giá trị: ( v_i ), ( i = 1..12 )
* Sức chứa balo: ( W )

#### Task 2 – TSP

* Tập thành phố:
  $$
  C = {c_1, c_2, ..., c_6}
  $$
* Ma trận khoảng cách:
  $$
  D = (d_{ij}), \quad i,j = 1..6
  $$

---

### 1.3 Output

#### Task 1 – Knapsack

Vector nhị phân:
$$
x = (x_1, x_2, ..., x_{12}), \quad x_i \in {0,1}
$$

#### Task 2 – TSP

Một hoán vị:
$$
\pi = (\pi_1, \pi_2, ..., \pi_6)
$$

---

### 1.4 Objective

#### Knapsack (Maximize)

$$
\max \sum_{i=1}^{12} v_i x_i
$$

#### TSP (Minimize)

$$
\min \sum_{k=1}^{5} d_{\pi_k, \pi_{k+1}}
$$

---

### 1.5 Constraints

#### Knapsack

$$
\sum_{i=1}^{12} w_i x_i \leq W
$$

#### TSP

* Mỗi thành phố được đi đúng một lần
* Không lặp lại thành phố
* Không yêu cầu quay về điểm xuất phát

---

## 2. Applying MFEA

### 2.1 Unified Representation (USS)

Biểu diễn mỗi cá thể bằng vector số thực:

$$
\mathbf{x} = (x_1, x_2, ..., x_{12}), \quad x_i \in [0,1]
$$

Đây là **random-key encoding**

---

### 2.2 Decoding Operator

#### Task 1 – Knapsack

$$
x_i > 0.5 \Rightarrow x_i = 1, \quad \text{ngược lại } x_i = 0
$$

---

#### Task 2 – TSP

* Lấy 6 phần tử đầu:
  $$
  (x_1, x_2, ..., x_6)
  $$
* Sắp xếp tăng dần → tạo permutation

---

### 2.3 Crossover

Áp dụng khi:

* Hai cá thể có cùng skill-factor
* Hoặc với xác suất ( rmp )

Công thức:
$$
o = \alpha p_a + (1 - \alpha) p_b
$$

---

### 2.4 Mutation

Gaussian mutation:
$$
x_i' = x_i + \mathcal{N}(0, \sigma^2)
$$

Giới hạn:
$$
x_i' \in [0,1]
$$

---

### 2.5 Skill Factor

$$
\tau_i = \arg\min_j (r_{ij})
$$

Cá thể thuộc task mà nó có rank tốt nhất

---

### 2.6 Scalar Fitness

$$
\varphi_i = \frac{1}{\min_j (r_{ij})}
$$

Dùng để so sánh toàn bộ quần thể

---

## 3. Summary

* Một quần thể chung cho tất cả các task
* Một biểu diễn duy nhất (real-coded vector)
* Mỗi task có **decoding riêng**
* Cho phép **knowledge transfer giữa các task thông qua crossover**

---

## 4. Key Insight

> MFEA không giải từng bài toán riêng lẻ, mà tận dụng sự tương đồng giữa các bài toán để cải thiện hiệu suất thông qua cơ chế chia sẻ thông tin (knowledge transfer).

Dưới đây là phiên bản **Markdown chuẩn, clean, dễ render đẹp trong VS Code / GitHub / Overleaf** 👇

---

## Mã giả rút gọn theo bài toán Knapsack–TSP

### **Input**

* Task 1: 0-1 Knapsack (12-D)
* Task 2: TSP (6-D)
* ( N ): kích thước quần thể
* ( G ): số thế hệ
* ( rmp ): xác suất lai khác tác vụ
* ( p_c ): xác suất lai ghép
* ( p_m ): xác suất đột biến

---

### **Output**

* Nghiệm tốt nhất cho Knapsack
* Nghiệm tốt nhất cho TSP

---

### **Algorithm**

```text
1. Khởi tạo quần thể P gồm N vector số thực 12 chiều

2. Với mỗi cá thể x trong P:
      - Decode x cho Knapsack
      - Decode x cho TSP
      - Tính cost_knapsack(x), cost_tsp(x)

3. Xếp hạng cá thể trên từng task
4. Gán skill factor và scalar fitness

5. For gen = 1 to G do

6.     Khởi tạo quần thể con O = ∅

7.     While |O| < N do
8.         Chọn ngẫu nhiên hai cha mẹ pa, pb

9.         If cùng skill factor hoặc rand() < rmp then
10.            Lai ghép pa, pb để sinh oa, ob
11.            Gán skill factor cho oa, ob từ cha hoặc mẹ
12.        Else
13.            Đột biến pa để tạo oa
14.            Đột biến pb để tạo ob
15.            Giữ skill factor tương ứng
16.        End If

17.        Đưa oa, ob vào O
18.     End While

19.     Với mỗi cá thể o trong O:
20.         If skill factor(o) = Knapsack then
21.             Decode o theo Knapsack và tính fitness
22.         Else
23.             Decode o theo TSP và tính fitness
24.         End If
25.     End For

26.     R = P ∪ O
27.     Tính rank lại trên từng task
28.     Cập nhật skill factor, scalar fitness
29.     Chọn N cá thể tốt nhất từ R làm quần thể mới P

30. End For

31. Xuất nghiệm tốt nhất cho từng task
```

---
