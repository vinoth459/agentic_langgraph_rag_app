const form = document.querySelector("#login-form");
    const errorBox = document.querySelector("#error");
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorBox.textContent = "";
      try {
        const sessionResponse = await fetch("/api/session");
        const session = await sessionResponse.json();
        const response = await fetch("/api/login", {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "x-csrf-token": session.csrf_token
          },
          body: JSON.stringify({
            username: form.username.value,
            password: form.password.value
          })
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.detail || "Sign-in failed.");
        window.location.assign("/");
      } catch (error) {
        errorBox.textContent = error.message;
      }
    });
