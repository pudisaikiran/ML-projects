# mkdir -p ~/.streamlit/

# echo "\
# [server]\n\
# port = $PORT\n\
# enableCORS = false\n\
# headless = true\n\
# \n\
# " > ~/.streamlit/config.toml




mkdir -p ~/.streamlit/

echo "\
[server]\n\
headless = true\n\
port = $PORT\n\
enableCORS = false\n\
" > ~/.streamlit/config.toml