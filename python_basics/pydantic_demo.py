from pydantic import BaseModel

class Student(BaseModel):
    name : str


stu1 = {'name': 'Anubhav'}

stu = Student(**stu1)
print(stu)