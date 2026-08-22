-- Q2: Which customer profiles have the highest churn risk rate based on gender?

WITH MainTbl AS (
    SELECT
        Gender,
        COUNT(*) AS TotalCustomer,
        SUM(Churned) AS TotalChurn
    FROM demographic
    GROUP BY Gender
)

SELECT
    *,
    CONCAT(
        ROUND((TotalChurn * 100.0 / TotalCustomer), 2),
        '%'
    ) AS ChurnRate
FROM MainTbl;


