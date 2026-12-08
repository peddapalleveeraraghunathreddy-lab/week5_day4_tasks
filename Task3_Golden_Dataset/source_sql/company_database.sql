-- ABC Technologies fictional training database
CREATE TABLE departments (
    department_id INTEGER PRIMARY KEY,
    department_name VARCHAR(100) NOT NULL
);
CREATE TABLE employees (
    employee_id VARCHAR(10) PRIMARY KEY,
    employee_name VARCHAR(100) NOT NULL,
    department_id INTEGER REFERENCES departments(department_id),
    job_title VARCHAR(100),
    location VARCHAR(100),
    employment_status VARCHAR(30)
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_name VARCHAR(100),
    order_status VARCHAR(30),
    total_amount DECIMAL(10,2)
);
INSERT INTO departments VALUES
(1, 'Engineering'), (2, 'Human Resources'), (3, 'Finance'), (4, 'Sales');
INSERT INTO employees VALUES
('E101', 'Aarav Kumar', 1, 'Software Engineer', 'Hyderabad', 'Active'),
('E102', 'Sana Patel', 2, 'HR Executive', 'Chennai', 'Active'),
('E103', 'Ishaan Reddy', 3, 'Financial Analyst', 'Hyderabad', 'Active'),
('E104', 'Meera Shah', 1, 'Data Engineer', 'Bengaluru', 'Active'),
('E105', 'Kabir Nair', 4, 'Sales Associate', 'Pune', 'Inactive'),
('E106', 'Anaya Das', 3, 'Accountant', 'Mumbai', 'Active');
INSERT INTO orders VALUES
(5001, 'Northwind Stores', 'Delivered', 12500.00),
(5002, 'Blue Sky Retail', 'Processing', 8400.00),
(5003, 'Northwind Stores', 'Shipped', 5600.00),
(5004, 'Greenfield Labs', 'Cancelled', 2300.00);
