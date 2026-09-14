-- Additive migration for databases initialized before car_number existed.
-- Existing rows receive a placeholder so the NOT NULL constraint can apply.
ALTER TABLE reservations ADD COLUMN IF NOT EXISTS car_number TEXT;
UPDATE reservations SET car_number = 'UNKNOWN' WHERE car_number IS NULL;
ALTER TABLE reservations ALTER COLUMN car_number SET NOT NULL;
