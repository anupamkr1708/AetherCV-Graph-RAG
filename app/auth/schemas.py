from pydantic import BaseModel, EmailStr, Field



class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(
        min_length=8,
        max_length=128,
    )


class UserLogin(BaseModel):
    email: EmailStr
    password: str = Field(
        min_length=8,
        max_length=128,
    )


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
