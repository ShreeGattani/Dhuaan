# One image for every Dhuaan Lambda; template.yaml picks the handler per function.
FROM public.ecr.aws/lambda/python:3.12

COPY requirements-lambda.txt .
RUN pip install --no-cache-dir -r requirements-lambda.txt

COPY config ${LAMBDA_TASK_ROOT}/config
COPY dhuaan ${LAMBDA_TASK_ROOT}/dhuaan

CMD ["dhuaan.handlers.api_handler.handler"]
