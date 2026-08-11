-- Working hours
INSERT INTO working_hours (day_of_week, open_time, close_time) VALUES
    ('Monday',    '08:00', '20:00'),
    ('Tuesday',   '08:00', '20:00'),
    ('Wednesday', '08:00', '20:00'),
    ('Thursday',  '08:00', '20:00'),
    ('Friday',    '08:00', '22:00'),
    ('Saturday',  '10:00', '22:00'),
    ('Sunday',    '10:00', '18:00')
ON CONFLICT (day_of_week) DO UPDATE SET
    open_time = EXCLUDED.open_time,
    close_time = EXCLUDED.close_time;

-- Bookable spaces
INSERT INTO spaces (name, capacity, hourly_rate) VALUES
    ('Studio A',        8,  45.00),
    ('Studio B',        4,  30.00),
    ('Conference Room', 12, 60.00),
    ('Event Hall',      50, 150.00)
ON CONFLICT (name) DO UPDATE SET
    capacity = EXCLUDED.capacity,
    hourly_rate = EXCLUDED.hourly_rate;

-- Sample availability for the coming week (space_id 1=Studio A, 2=Studio B, 3=Conference Room, 4=Event Hall)
INSERT INTO availability (space_id, date, start_time, end_time, is_available) VALUES
    (1, '2026-08-11', '09:00', '11:00', TRUE),
    (1, '2026-08-11', '11:00', '13:00', FALSE),
    (1, '2026-08-12', '09:00', '11:00', TRUE),
    (2, '2026-08-11', '10:00', '12:00', TRUE),
    (2, '2026-08-12', '14:00', '16:00', TRUE),
    (3, '2026-08-11', '13:00', '15:00', TRUE),
    (3, '2026-08-13', '09:00', '11:00', FALSE),
    (4, '2026-08-15', '18:00', '22:00', TRUE)
ON CONFLICT (space_id, date, start_time, end_time) DO UPDATE SET
    is_available = EXCLUDED.is_available;