import os
from sqlalchemy import create_engine, text, inspect
from dotenv import load_dotenv

load_dotenv()


def migrate_database():
    """Migrate from fingerprint_templates to voiceprint_templates"""

    engine = create_engine(os.environ.get("DB_URI"))

    print("=" * 60)
    print("VOICE BIOMETRIC DATABASE MIGRATION")
    print("=" * 60)

    with engine.connect() as conn:
        inspector = inspect(engine)
        existing_tables = inspector.get_table_names()

        print(f"\nExisting tables: {existing_tables}")

        # Check if we need to migrate
        if 'voiceprint_templates' in existing_tables:
            print("\n✓ voiceprint_templates table already exists")
            response = input("Drop and recreate? (yes/no): ")
            if response.lower() != 'yes':
                print("Migration cancelled")
                return

        # Step 1: Create new voiceprint_templates table
        print("\n[1/5] Creating voiceprint_templates table...")

        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS voiceprint_templates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                template_data BLOB NOT NULL,
                template_hash VARCHAR(64) NOT NULL UNIQUE,
                sample_rate INTEGER DEFAULT 16000,
                duration_seconds INTEGER DEFAULT 3,
                audio_format VARCHAR(20) DEFAULT 'MFCC',
                quality_score DECIMAL(5, 2) NOT NULL,
                pitch_mean DECIMAL(8, 2),
                confidence_level DECIMAL(5, 2),
                is_active BOOLEAN DEFAULT 1,
                enrollment_date DATETIME NOT NULL,
                last_verified DATETIME,
                verification_count INTEGER DEFAULT 0,
                FOREIGN KEY (student_id) REFERENCES students(id)
            )
        """))

        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_voiceprint_student ON voiceprint_templates(student_id)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_voiceprint_hash ON voiceprint_templates(template_hash)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_voiceprint_active ON voiceprint_templates(is_active)"))

        print("✓ voiceprint_templates table created")

        # Step 2: Migrate data if fingerprint_templates exists
        if 'fingerprint_templates' in existing_tables:
            print("\n[2/5] Migrating data from fingerprint_templates...")

            result = conn.execute(text("""
                INSERT INTO voiceprint_templates 
                (student_id, template_data, template_hash, quality_score, 
                 is_active, enrollment_date, verification_count)
                SELECT 
                    student_id, 
                    template_data, 
                    template_hash, 
                    quality_score,
                    is_active, 
                    enrollment_date,
                    0
                FROM fingerprint_templates
            """))

            print(f"✓ Migrated {result.rowcount} voiceprint records")
        else:
            print("\n[2/5] No fingerprint_templates to migrate")

        # Step 3: Update verification_attempts foreign key
        print("\n[3/5] Updating verification_attempts table...")

        # Check if we need to update the foreign key
        try:
            conn.execute(text("""
                CREATE TABLE verification_attempts_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    exam_id INTEGER NOT NULL,
                    student_id INTEGER,
                    template_matched INTEGER,
                    verification_timestamp DATETIME NOT NULL,
                    verification_status VARCHAR(20) NOT NULL,
                    confidence_score DECIMAL(5, 2),
                    attempt_number INTEGER DEFAULT 1,
                    error_message TEXT,
                    FOREIGN KEY (exam_id) REFERENCES exams(id),
                    FOREIGN KEY (student_id) REFERENCES students(id),
                    FOREIGN KEY (template_matched) REFERENCES voiceprint_templates(id)
                )
            """))

            # Copy data
            conn.execute(text("""
                INSERT INTO verification_attempts_new
                SELECT * FROM verification_attempts
            """))

            # Replace old table
            conn.execute(text("DROP TABLE verification_attempts"))
            conn.execute(text("ALTER TABLE verification_attempts_new RENAME TO verification_attempts"))

            print("✓ verification_attempts updated")
        except Exception as e:
            print(f"⚠ verification_attempts update skipped: {e}")

        # Step 4: Add new indexes
        print("\n[4/5] Creating indexes...")

        indexes = [
            "CREATE INDEX IF NOT EXISTS ix_verification_exam ON verification_attempts(exam_id)",
            "CREATE INDEX IF NOT EXISTS ix_verification_student ON verification_attempts(student_id)",
            "CREATE INDEX IF NOT EXISTS ix_verification_timestamp ON verification_attempts(verification_timestamp)",
            "CREATE INDEX IF NOT EXISTS ix_attendance_exam ON attendance_records(exam_id)",
            "CREATE INDEX IF NOT EXISTS ix_attendance_student ON attendance_records(student_id)",
            "CREATE INDEX IF NOT EXISTS ix_exam_code ON exams(exam_code)",
            "CREATE INDEX IF NOT EXISTS ix_exam_date ON exams(exam_date)",
            "CREATE INDEX IF NOT EXISTS ix_student_reg ON students(registration_number)"
        ]

        for idx_sql in indexes:
            try:
                conn.execute(text(idx_sql))
            except Exception as e:
                print(f"  Warning: {e}")

        print("✓ Indexes created")

        # Step 5: Update Student table
        print("\n[5/5] Updating students table...")

        try:
            conn.execute(text("""
                ALTER TABLE students 
                ADD COLUMN updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            """))
            print("✓ Added updated_at column")
        except Exception as e:
            print(f"  updated_at column may already exist: {e}")

        conn.commit()

        print("\n" + "=" * 60)
        print("MIGRATION COMPLETED SUCCESSFULLY!")
        print("=" * 60)

        # Show statistics
        print("\nDatabase Statistics:")
        students_count = conn.execute(text("SELECT COUNT(*) FROM students")).scalar()
        voiceprints_count = conn.execute(text("SELECT COUNT(*) FROM voiceprint_templates")).scalar()
        exams_count = conn.execute(text("SELECT COUNT(*) FROM exams")).scalar()

        print(f"  Students: {students_count}")
        print(f"  Voiceprints: {voiceprints_count}")
        print(f"  Exams: {exams_count}")

        # Optional: Drop old table
        if 'fingerprint_templates' in existing_tables:
            print("\n" + "⚠" * 30)
            response = input("\nDrop old fingerprint_templates table? (yes/no): ")
            if response.lower() == 'yes':
                conn.execute(text("DROP TABLE fingerprint_templates"))
                conn.commit()
                print("✓ Old fingerprint_templates table dropped")
            else:
                print("✓ Old table kept for backup")

        print("\n✓ You can now restart your Flask application")
        print("✓ Remember to update imports in main.py:\n")
        print("  - FingerprintTemplate → VoiceprintTemplate")
        print("  - has_fingerprint → has_voiceprint")
        print("  - fingerprints → voiceprints")


if __name__ == "__main__":
    try:
        migrate_database()
    except Exception as e:
        print(f"\n❌ Migration failed: {e}")
        import traceback

        traceback.print_exc()