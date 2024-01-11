CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    age INTEGER
);

INSERT INTO users VALUES
    (1, 'Ada', 37),
    (2, 'Linus', 24),
    (3, 'Grace', 30);

CREATE INDEX age_idx ON users(age);
ANALYZE users;
EXPLAIN SELECT name FROM users WHERE age > 25 ORDER BY name;
SELECT name FROM users WHERE age > 25 ORDER BY name;
