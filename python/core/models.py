from django.db import models
from django.contrib.auth.models import User


class Teacher(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE)

    def __str__(self):
        return self.user.username

class Student(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE)
    xp = models.IntegerField(default=0)
    hp = models.IntegerField(default=100)
    level = models.IntegerField(default=1)
    coins = models.IntegerField(default=0)
    mana = models.IntegerField(default=0)
    attendance_percentage = models.FloatField(default=0)
    note = models.TextField(blank=True, default="")

    def __str__(self):
        return self.user.username

class Subject(models.Model):
    name = models.CharField(max_length=100)

    def __str__(self):
        return self.name

class Subtopic(models.Model):
    subject = models.ForeignKey(Subject, on_delete=models.CASCADE)
    name = models.CharField(max_length=100)

    def __str__(self):
        return f"{self.subject.name} - {self.name}"


class Quiz(models.Model):
    title = models.CharField(max_length=200)
    max_score = models.IntegerField()
    subtopic = models.ForeignKey(Subtopic, on_delete=models.CASCADE)

    def __str__(self):
        return f"{self.title} ({self.subtopic.name})"


class Score(models.Model):
    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    quiz = models.ForeignKey(Quiz, on_delete=models.CASCADE)
    score_achieved = models.IntegerField()
    submission_date = models.DateTimeField(auto_now_add=True)
    xp_awarded = models.IntegerField(default=0)

    def __str__(self):
        return f'{self.student.user.username} - {self.quiz.title}'

class Attendance(models.Model):
    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    date = models.DateField()
    present = models.BooleanField(default=False)

    def __str__(self):
        return f"{self.student.user.username} - {self.date} - {'Present' if self.present else 'Absent'}"


    def __str__(self):
        return f"{self.subtopic.name}: {self.question[:30]}..."


# SWOT model should be at the top level, not nested inside Flashcard
class SWOT(models.Model):
    student = models.OneToOneField(Student, on_delete=models.CASCADE)
    strengths = models.TextField(blank=True)
    weaknesses = models.TextField(blank=True)
    opportunities = models.TextField(blank=True)
    threats = models.TextField(blank=True)

    def __str__(self):
        return f'SWOT for {self.student.user.username}'

