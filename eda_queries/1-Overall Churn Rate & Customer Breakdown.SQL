-- Q1: What is the total customer count, total churned customers, and the overall churn rate?

SELECT 
    COUNT(*) AS TotalCustomers,
    SUM(Churned) AS TotalChurned,
    ROUND(100.0 * SUM(Churned) / COUNT(*), 2) AS ChurnRatePercent
FROM demographic;