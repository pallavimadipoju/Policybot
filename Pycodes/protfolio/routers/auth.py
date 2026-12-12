import jwt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

router = APIRouter(prefix="/auth", tags=["auth"])

SECRET = "change-this-secret"   # put in .env for real use
oauth2 = OAuth2PasswordBearer(tokenUrl="/auth/login")

# demo users (use a database + hashed passwords in real apps)
USERS = {
    "emp1":   {"password": "emp123",   "role": "employee"},
    "hr1":    {"password": "hr123",    "role": "hr"},
    "admin1": {"password": "admin123", "role": "admin"},
}


@router.post("/login")
def login(form: OAuth2PasswordRequestForm = Depends()):
    user = USERS.get(form.username)
    if not user or user["password"] != form.password:
        raise HTTPException(status_code=401, detail="Wrong username or password")
    token = jwt.encode({"sub": form.username, "role": user["role"]}, SECRET, algorithm="HS256")
    return {"access_token": token, "token_type": "bearer"}


def get_current_user(token: str = Depends(oauth2)):
    try:
        return jwt.decode(token, SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token")