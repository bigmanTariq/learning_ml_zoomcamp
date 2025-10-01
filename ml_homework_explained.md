# ML ZoomCamp Homework 1 - Car Data Detective Work! 🕵️‍♂️🚗

## What We're Doing
You're like a data detective solving mysteries about cars! This homework teaches you the basics of working with data and doing your first machine learning.

## Setting Up Your Detective Kit 🛠️

First, you need to install your tools (like getting a magnifying glass and notebook):
- **Python** - Your main detective language
- **NumPy** - For math calculations
- **Pandas** - For organizing data in tables
- **Matplotlib & Seaborn** - For drawing charts and graphs

Think of these like different tools in a detective's toolkit!

## The Mystery: Car Fuel Efficiency Dataset 🚗💨

You download a big list of cars with lots of information about each one. It's like getting a huge phone book, but instead of people's names and numbers, it has cars and their details!

---

## Question 1: What Version Detective Tool? 🏷️
**The Question:** What's the version of Pandas you installed?

**What You Do:**
```python
pd.__version__
```

**Why This Matters:** It's like checking if you have the newest version of your favorite app. Different versions might work differently!

---

## Question 2: How Many Cars Are We Investigating? 📊
**The Question:** How many records (cars) are in the dataset?

**What You Do:**
```python
len(df)  # or df.shape[0]
```

**Like This:** Imagine counting how many trading cards you have in your collection. Each row is one car!

**Answer Options:** 4704, 8704, 9704, 17704

---

## Question 3: What Types of Fuel Do These Cars Drink? ⛽
**The Question:** How many different fuel types are in the dataset?

**What You Do:**
```python
df['fuel_type'].nunique()
```

**Like This:** It's like asking "How many different flavors of ice cream are in the freezer?" Some cars drink gasoline, some diesel, maybe others too!

**Answer Options:** 1, 2, 3, 4

---

## Question 4: Are There Missing Clues? 🧩
**The Question:** How many columns have missing values?

**What You Do:**
```python
df.isna().any().sum()
```

**Like This:** Sometimes when filling out forms, people skip questions. We're counting how many types of information have blanks.

**Answer Options:** 0, 1, 2, 3, 4

---

## Question 5: Which Asian Car is the Champion? 🏆
**The Question:** What's the maximum fuel efficiency of cars from Asia?

**What You Do:**
```python
df[df['origin'] == 'Asia']['fuel_efficiency_mpg'].max()
```

**Like This:** Out of all the Asian cars, which one can go the farthest on one gallon of gas? It's like finding the fastest runner in the Asian team!

**Answer Options:** 13.75, 23.75, 33.75, 43.75

---

## Question 6: The Missing Horsepower Mystery 🔧
**The Question:** Does filling missing horsepower values change the median?

**What You Do:**
1. Find the median horsepower: `df['horsepower'].median()`
2. Find the most common horsepower: `df['horsepower'].mode()[0]`
3. Fill missing values with the most common: `df['horsepower'].fillna(mode_value, inplace=True)`
4. Check median again: `df['horsepower'].median()`

**Like This:** Some cars are missing their "strength" information. We fill in the blanks with the most popular strength, then see if the middle value changed.

**Answer Options:** Yes it increased, Yes it decreased, No

---

## Question 7: The Big Math Magic! 🎩✨
**The Question:** What's the sum of all elements in the result?

This is where we do our first machine learning! Here's what happens step by step:

### Step 1: Pick Our Asian Cars 🌏
```python
asian_cars = df[df['origin'] == 'Asia'][['vehicle_weight', 'model_year']]
X = asian_cars.head(7).to_numpy()
```
**Like This:** We pick 7 Asian cars and only look at their weight and birth year.

### Step 2: Create Mystery Numbers 🎯
```python
y = np.array([1100, 1300, 800, 900, 1000, 1100, 1200])
```
**Like This:** These are 7 mystery numbers we want to predict using car weight and year.

### Step 3: The Magic Math Formula 🧮
```python
XTX = X.T @ X                    # Matrix multiplication magic
XTX_inv = np.linalg.inv(XTX)     # Find the "opposite"
w = XTX_inv @ X.T @ y            # Final magic calculation
```

**What's Happening:** 
- We flip our data table sideways (`X.T`)
- We multiply it with itself (`X.T @ X`)
- We find the mathematical "opposite" (`inv`)
- We do more multiplication to get our magic coefficients (`w`)

### Step 4: Add Them All Up! ➕
```python
w_sum = np.sum(w)
```

**Like This:** We add all our magic numbers together to get one final answer.

**Answer Options:** 0.05, 10.5, 15.15, 1

---

## What Did We Just Do? 🤔

**You just did LINEAR REGRESSION!** 🎉

Think of it like this:
- You have 7 cars with their weight and year
- You have 7 mystery numbers
- The computer found the best way to guess those mystery numbers using weight and year
- It's like finding a recipe: "Take the weight, multiply by this number, add the year multiplied by that number, and you get close to the mystery number!"

The magic coefficients (`w`) are like the recipe ingredients that tell you how much weight and year matter for predicting your mystery numbers.

## Why This Matters 🌟

This is the foundation of machine learning! You're teaching computers to find patterns and make predictions. Car companies use this to predict:
- How much fuel a new car design will use
- What price a car should be
- How popular a car model will be

You just took your first step into the world of AI and machine learning! 🚀

**Remember:** The sum of all elements in `w` is your final answer for Question 7!