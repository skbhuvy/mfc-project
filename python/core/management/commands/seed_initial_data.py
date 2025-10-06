from django.core.management.base import BaseCommand
from django.contrib.auth.models import User
from core.models import Teacher, Student, Subject, Subtopic, Quiz, Score
import random

class Command(BaseCommand):
    help = 'Seed initial data for gamified learning platform'

    def handle(self, *args, **kwargs):
        # Create Teachers
        teachers = []
        for i in range(1, 3):
            username = f'teacher{i}'
            user, created = User.objects.get_or_create(username=username)
            if created:
                user.set_password(f'teacherpass{i}')
                user.save()
            teacher, _ = Teacher.objects.get_or_create(user=user)
            teachers.append(teacher)
        self.stdout.write(self.style.SUCCESS('Created 2 teachers'))

        # Create Students
        students = []
        for i in range(1, 11):
            username = f'student{i}'
            user, created = User.objects.get_or_create(username=username)
            if created:
                user.set_password(f'studentpass{i}')
                user.save()
            student, _ = Student.objects.get_or_create(user=user)
            students.append(student)
        self.stdout.write(self.style.SUCCESS('Created 10 students'))

        # Create Subject
        subject, _ = Subject.objects.get_or_create(name='DSA')
        self.stdout.write(self.style.SUCCESS('Created subject DSA'))

        # Create Subtopics
        subtopics_list = ['Array', 'Stack', 'Queue', 'Tree', 'Linked List']
        subtopics = []
        for name in subtopics_list:
            subtopic, _ = Subtopic.objects.get_or_create(subject=subject, name=name)
            subtopics.append(subtopic)
        self.stdout.write(self.style.SUCCESS('Created subtopics'))

        # Create Quizzes for each subtopic
        quizzes = []
        for subtopic in subtopics:
            quiz, _ = Quiz.objects.get_or_create(title=f'{subtopic.name} MCQ', max_score=10, subtopic=subtopic)
            quizzes.append(quiz)
        self.stdout.write(self.style.SUCCESS('Created quizzes for each subtopic'))



        # Simulate attendance for 30 days and assign scores with proper improvement logic
        total_days = 30

        for student in students:
            present_days = random.randint(20, 30)
            student.attendance_percentage = round((present_days / total_days) * 100, 2)
            student.save()

            # Remove old scores for this student
            Score.objects.filter(student=student).delete()

            # Assign scores for each quiz and calculate XP, mana, coins
            scores_for_quizzes = []
            score_val = random.randint(3, 7)
            scores_for_quizzes.append(score_val)
            for i in range(1, len(quizzes)):
                prev = scores_for_quizzes[-1]
                change = random.choices([-2, -1, 0, 1, 2], weights=[1,2,3,2,1])[0]
                new_score = min(10, max(0, prev + change))
                scores_for_quizzes.append(new_score)

            total_xp = 0
            total_mana = 0
            total_score = 0
            for idx, quiz in enumerate(quizzes):
                score_val = scores_for_quizzes[idx]
                total_score += score_val
                if idx == 0:
                    xp_val = 5
                    mana_val = 2
                else:
                    prev_score = scores_for_quizzes[idx-1]
                    if score_val > prev_score:
                        xp_val = 10
                        mana_val = 5
                    elif score_val == prev_score:
                        xp_val = 5
                        mana_val = 2
                    else:
                        xp_val = 2
                        mana_val = 1
                total_xp += xp_val
                total_mana += mana_val
                Score.objects.create(student=student, quiz=quiz, score_achieved=score_val, xp_awarded=xp_val)

            avg_score = total_score / len(quizzes)
            coins = int((student.attendance_percentage + avg_score * 10) / 2)
            # HP: 50 + mana*2 + XP*0.5, capped at 100
            hp = min(100, int(50 + total_mana * 2 + total_xp * 0.5))
            # Level: 1 + (XP + mana) // 60
            level = 1 + (total_xp + total_mana) // 60

            student.xp = total_xp
            student.mana = total_mana
            student.coins = coins
            student.hp = hp
            student.level = level
            student.save()

            # Fill notes for student based on scores
            feedback = []
            for idx, quiz in enumerate(quizzes):
                score_val = scores_for_quizzes[idx]
                if score_val >= 8:
                    feedback.append(f"Great job in {quiz.subtopic.name}! Keep it up.")
                elif score_val >= 5:
                    feedback.append(f"Good effort in {quiz.subtopic.name}. You can do even better!")
                else:
                    feedback.append(f"You need to review {quiz.subtopic.name}. Try revising the concepts.")
            # Save notes in SWOT (or another notes model if you prefer)
            from core.models import SWOT
            swot, _ = SWOT.objects.get_or_create(student=student)
            swot.strengths = feedback[0]
            swot.weaknesses = feedback[1]
            swot.opportunities = feedback[2]
            swot.threats = feedback[3]
            swot.save()
            # Save combined feedback in Student.note
            student.note = " | ".join(feedback)
            student.save()

        self.stdout.write(self.style.SUCCESS('Assigned calculated scores, XP, mana, coins, level, and attendance to students'))

        self.stdout.write(self.style.SUCCESS('Seeding complete!'))
