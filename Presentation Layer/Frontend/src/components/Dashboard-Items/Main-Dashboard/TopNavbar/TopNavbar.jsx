import "./TopNavbar.css";
import { FaBell, FaQuestionCircle } from "react-icons/fa";
import { useState, useRef, useEffect } from "react";
import userimg from "../../../../assets/user.png";

function TopNavbar() {
   const[showNotifications, setShowNotifications] = useState(false);
   const notificationRef = useRef(null);
   useEffect(() => {
        function handleClickOutside(event){
            if(
                notificationRef.current &&
                !notificationRef.current.contains(event.target)
            ){
                setShowNotifications(false);
            }
        }
    document.addEventListener(
        "mousedown",
        handleClickOutside
    );
    return () => {
        document.removeEventListener(
            "mousedown",
            handleClickOutside
        );
    };
    }, []);
   const hour = new Date().getHours();
   let greeting = "Good Evening";
   if(hour < 12){
      greeting = "Good Morning";
   }
   else if(hour < 18){
      greeting = "Good Afternoon";
   }

  return (
      <div className="top-navbar-adm">
        <div className="admin-info">
          <p className="welcome-text-adm">{greeting},</p>

          <div className="admin-name-row">
            <h1>Code Jackers 👋 - Protect Your Prompts. Preserve Your Privacy.</h1>
          </div>

          <p className="admin-role">
            We automatically detect and mask sensitive information before sending your prompt to AI.
          </p>
        </div>

        <div className="nav-actions-adm">

          <div className="help-wrapper-adm">
            <FaQuestionCircle className="help-icon-adm" title="Help"/>
          </div>

          <div className="notification-wrapper-adm" ref={notificationRef} onClick={() => {
            setShowNotifications(prev => !prev);
            }}>
            <FaBell className="bell-icon-adm"/>

            <span className="notification-badge-adm">
              5
            </span>

            {
              showNotifications && (
                <div className="notification-dropdown-adm">
                  <h4>Notifications</h4>

                  <div className="notification-item-adm">
                    🚨 Sensitive Data Found
                  </div>

                  <div className="notification-item-adm">
                    API Key Found
                  </div>

                  <div className="notification-item-adm">
                    Ready for next prompt?
                  </div>

                  <div className="notification-item-adm">
                    80% Limit Completed
                  </div>
                </div>
              )
            }
          </div>
         <div className="divider-adm"></div>
         
          <div className="profile-adm">
            <img
              src={userimg}
              alt="user"
            />
            <span className="online-dot-adm"></span>
         </div>
        </div>
      </div>
    );
}

export default TopNavbar;