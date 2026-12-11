# ECO346 - Assignment 2

Student ID: FA24-BED-078

## Figure 1: Slopegraph

This figure shows the World Rank of six countries (CAN, TUR, VNM, KHM, EGY, PAK) across three indices I1, I2, and I3.

Cambodia (KHM) is highlighted in red. All other countries are shown in grey.

## Files

- code/figure1.py - Python code to generate Figure 1
- figures/Figure1_Slopegraph.svg - Figure 1 in SVG format

## How to run

1. Open code/figure1.py
2. Run the code in Python / Google Colab
3. The figure will be saved as figures/Figure1_Slopegraph.svg
### Question 1: Written Answer

<<<<<<< HEAD
Changing the indicators from I1 to I3 moved the countries' rankings more than changing the formula from I1 to I2. The geometric mean (I2) produced only small changes compared with the arithmetic mean (I1). However, adding female labour force participation in I3 changed several countries' positions. Cambodia improved from rank 106 to rank 92. This suggests that female labour force participation provides additional information that is not fully captured by the first five indicators. The correlation analysis in Question 2 will help explain this effect. A single league table should not be treated as a complete measure of a country's overall development.Cambodia's ranks were 106 under I1, 106 under I2 and 92 under I3.
=======
Changing the aggregation formula from I1 (arithmetic mean) to I2 (geometric mean) produced only small changes in country rankings. However, changing the indicators from I1 to I3 caused larger changes because I3 includes female labour force participation. Cambodia's ranks were 106 under I1, 106 under I2 and 92 under I3. This improvement suggests that female labour force participation provides additional information about development. The correlation analysis in Question 2 shows that female labour force participation is the least correlated indicator with the other indicators. Therefore, including it captures a different dimension of development. However, rankings depend on the selected indicators, normalization and aggregation method, so they should not be treated as a complete measure of development.
>>>>>>> 36d4a9df620ff6b24b8ad0a89dd52ea1effc3de6

### Question 2: Written Answer

The Spearman correlation heatmap shows that GDP per capita, life expectancy, under-5 mortality, tertiary enrollment, internet use, fertility and urban population are generally strongly correlated with each other. Female labour force participation is the least correlated indicator, with correlations ranging from -0.07 to 0.13 with the other indicators. This suggests that it provides different information and captures a separate aspect of development. Including it can make the development index more comprehensive. Vietnam provides an interesting example in the country profiles: it has a relatively low GDP score but a high female labour force participation score. This differs from the general pattern of strong correlations between GDP and other indicators. I used small multiples because they make each country's strengths and weaknesses easier to identify, although comparing countries on one indicator is less direct.
### Question 3: Written Answer

The four panels illustrate Cambodia's long-run economic growth from 1950 to 2022. Panel (a) shows GDP per capita on a linear scale, emphasizing absolute increases, while Panel (b) uses a logarithmic scale. The logarithmic scale provides a clearer picture of proportional growth because equal percentage changes appear comparable over time. I chose 1950 as the base year in Panel (c) because it is the starting year of the analysis. Using another base year would change the index values and reference point, but not the actual GDP growth pattern. Panel (d) compares log GDP per capita with a centered five-year moving average and the Hodrick-Prescott trend (lambda = 100). During 2018–2022, both trend lines remain very close, with the moving average slightly below the HP trend. Their small difference occurs because the moving average uses local observations, whereas the HP filter produces a smoother long-term trend. Cambodia's GDP per capita increased from 768.00 in 1950 to 3,944.25 in 2022, giving an average annual growth rate of 2.27%. Overall, Cambodia experienced substantial long-run economic growth.
### Question 4: Written Answer

The GDP per capita comparison shows substantial differences in income levels across 141 countries from 1950 to 2022. The six assigned countries also follow different growth paths. Cambodia's GDP per capita doubled for the first time in 1985, while Turkiye doubled in 1969, Canada in 1976, Egypt in 1978, Viet Nam in 1995 and Pakistan in 1983. Figure 4b shows how GDP per capita changed before and after each country's doubling year, making it easier to compare their growth patterns around this event. The sigma convergence figure compares the dispersion of log GDP per capita over time. For the six assigned countries, the standard deviation decreased from 0.99 in 1950 to 0.94 in 2022, suggesting slight convergence. In contrast, for all 141 countries, it increased from 0.94 to 1.27, indicating divergence. However, the six-country result is limited to the assigned sample and cannot represent all countries. Overall, the six countries became slightly more similar in income levels, while global income differences increased.
