
FROM nginx:alpine

COPY docker/nginx.conf /etc/nginx/nginx.conf

WORKDIR /usr/share/nginx/html

RUN rm -rf ./*

COPY src/ ./

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]