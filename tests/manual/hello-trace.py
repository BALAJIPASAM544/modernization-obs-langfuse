from dotenv import load_dotenv
load_dotenv()
from langfuse import get_client

lf=get_client()
print("Auth OK:",lf.auth_check())

with lf.start_as_current_observation(name="hello-modernization") as span:
    span.update(input="test",output="ok")

lf.flush()