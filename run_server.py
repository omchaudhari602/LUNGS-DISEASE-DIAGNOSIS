import uvicorn
from app import app

print('starting uvicorn.run in-process')
uvicorn.run(app, host='127.0.0.1', port=8001, log_level='debug')
